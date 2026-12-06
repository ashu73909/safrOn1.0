"""Targeted checks for the paper's transactional index and resource policy."""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.core.device_state import DeviceState, ThermalState
from app.inference.llama_runtime import LlamaRuntime, PromptBudgetError
from app.inference.router import ResourceRouter
from app.main import app
from app.research import trace
from app.retrieval.hybrid import hybrid_search
from app.storage.manifest import IndexStore


def test_changed_chunk_keeps_unchanged_hashes_and_retrieval_equal(tmp_path, isolated_storage, fake_embeddings):
    from app.ingestion.indexer import ingest_file

    path = tmp_path / "report.txt"
    incremental = IndexStore(tmp_path / "incremental.db")
    full = IndexStore(tmp_path / "full.db")
    incremental.initialize()
    full.initialize()
    path.write_text("alpha alder field beacon birch cooling fins copper cedar bridge survey thursday")
    first = ingest_file(path, chunk_size_words=4, overlap_words=0, store=incremental)
    old = incremental.chunks(first["doc_id"])
    path.write_text("alpha alder field beacon birch cooling fins bronze cedar bridge survey thursday")
    updated = ingest_file(path, chunk_size_words=4, overlap_words=0, store=incremental)
    ingest_file(path, chunk_size_words=4, overlap_words=0, store=full)
    new = incremental.chunks(first["doc_id"])
    assert [row["hash"] for row in old][::2] == [row["hash"] for row in new][::2]
    assert updated["metrics"]["modified"] == 1
    assert updated["metrics"]["embedded_chunks"] == 1
    assert updated["metrics"]["embeddings_reused"] == 2
    assert updated["metrics"]["lexical_deletes"] == updated["metrics"]["vector_deletes"] == 1
    for query in ("copper cooling", "bronze fins", "cedar survey"):
        expected = [(hit["chunk_id"], hit["score"]) for hit in hybrid_search(query, store=full)]
        assert [(hit["chunk_id"], hit["score"]) for hit in hybrid_search(query, store=incremental)] == expected


def test_duplicate_and_rename_keep_shared_content(tmp_path, isolated_storage, fake_embeddings):
    from app.ingestion.indexer import ingest_file
    from app.storage.manifest import default_store

    path = tmp_path / "source.txt"
    path.write_text("alpha beta gamma delta")
    first = ingest_file(path)
    duplicate = ingest_file(path, "copy.txt")
    store = default_store()
    assert first["doc_id"] != duplicate["doc_id"]
    assert duplicate["metrics"]["embedded_chunks"] == 0
    store.rename(duplicate["doc_id"], "renamed.txt")
    deleted = store.delete(first["doc_id"])
    assert deleted["lexical_deletes"] == deleted["vector_deletes"] == 0
    assert hybrid_search("alpha")[0]["filename"] == "renamed.txt"
    store.delete(duplicate["doc_id"])
    assert hybrid_search("alpha") == []


def test_embedding_failure_rolls_back_and_concurrent_reader_sees_old_snapshot(
        tmp_path, isolated_storage, fake_embeddings, monkeypatch):
    from app.ingestion.indexer import ingest_file
    from app.retrieval.bm25_index import bm25_index
    from app.storage.manifest import default_store

    path = tmp_path / "report.txt"
    path.write_text("beacon red atlas")
    before = ingest_file(path)
    store = default_store()
    original_version = store.version()
    path.write_text("beacon orange atlas")
    started, resume = Event(), Event()

    def fail(text):
        started.set()
        if not resume.wait(5):
            raise TimeoutError("Test did not release the embedder.")
        raise RuntimeError("Injected embedding failure")

    monkeypatch.setattr(fake_embeddings, "embed", fail)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(ingest_file, path)
        try:
            assert started.wait(5)
            assert "red" in bm25_index.search("beacon")[0]["text"]
            assert store.version() == original_version
        finally:
            resume.set()
        with pytest.raises(RuntimeError, match="Injected embedding failure"):
            pending.result()
    assert store.version() == original_version
    assert store.chunks(before["doc_id"])[0]["text"] == "beacon red atlas"
    assert store.history("index")[0]["status"] == "failed"


def test_parse_failure_and_model_migration_keep_manifest(tmp_path, isolated_storage, fake_embeddings, monkeypatch):
    from app.ingestion.indexer import ingest_file
    from app.retrieval.vector_index import vector_index
    from app.storage.manifest import default_store

    path = tmp_path / "report.txt"
    path.write_text("water elevation calibration")
    doc = ingest_file(path)
    path.write_text("")
    with pytest.raises(ValueError, match="No extractable text"):
        ingest_file(path)
    monkeypatch.setattr(fake_embeddings, "fingerprint", lambda: "embedding-model-v2")
    assert vector_index.search("calibration") == []
    store = default_store()
    assert store.backfill(fake_embeddings)["embedded_chunks"] == 1
    reopened = IndexStore(store.path)
    reopened.initialize()
    assert reopened.chunks(doc["doc_id"])[0]["text"] == "water elevation calibration"
    assert vector_index.search("calibration")[0]["doc_id"] == doc["doc_id"]


def test_router_recovery_requires_margin_cadence_and_three_samples(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "ROUTER_SAMPLE_SECONDS", 10)
    monkeypatch.setattr(settings, "ROUTER_RECOVERY_SAMPLES", 3)
    now = 0
    router = ResourceRouter(lambda: now)
    healthy = DeviceState(4000, 8000, 20, 85, False, ThermalState.NORMAL)
    assert router.observe(healthy).tier == "Green"
    assert router.observe(replace(healthy, thermal_state=ThermalState.WARM)).tier == "Balanced"
    assert router.observe(replace(healthy, battery_percent=12)).tier == "Constrained"
    assert router.observe(replace(healthy, thermal_state=ThermalState.CRITICAL)).tier == "Critical"
    for now in (10, 20, 30):
        near_threshold = replace(healthy, battery_percent=10)
        assert router.observe(near_threshold).recovery_samples == 0
    for now, expected in ((40, 1), (41, 1), (50, 2)):
        decision = router.observe(healthy)
        assert decision.tier == "Critical"
        assert decision.recovery_samples == expected
    now = 60
    assert router.observe(healthy).tier == "Constrained"
    assert router.observe(healthy).recovery_samples == 0


def test_routing_preview_uses_same_policy_and_validates_sensors(isolated_storage):
    with TestClient(app) as client:
        invalid = client.post("/research/route", json={"battery": 150})
        assert invalid.status_code == 422
        response = client.post("/research/route", json={"battery": 7, "ram": 2200, "thermal": "warm"}).json()
        assert response["decision"]["tier"] == "Critical"
        assert response["decision"]["max_tokens"] == 96
        assert response["decision"]["top_k"] == 2
        assert response["decision"]["context"] == 1024
        assert trace()["hysteretic_transitions"] < trace()["threshold_only_transitions"]


def test_real_memory_floor_preempts_generation(isolated_storage, monkeypatch):
    from app.api import chat

    monkeypatch.setattr(chat.device_state_provider, "get_state",
                        lambda: DeviceState(100, 8000, 20, None, None, ThermalState.UNKNOWN))
    with TestClient(app) as client:
        response = client.post("/chat", json={"prompt": "Hello", "use_retrieval": False})
        assert response.status_code == 503
        assert "safety" in response.json()["detail"]


def test_generation_enforces_token_budget_and_token_boundary_stop(monkeypatch):
    import llama_cpp
    import app.inference.llama_runtime as module

    llama = LlamaRuntime()
    llama._llm = SimpleNamespace(
        n_ctx=lambda: 16, reset=lambda: None, generate=lambda *args, **kwargs: iter_tokens(),
        _model=SimpleNamespace(vocab=None), detokenize=lambda *args, **kwargs: b"partial",
    )
    monkeypatch.setattr(llama, "_prompt_ids", lambda *args: list(range(8)))
    monkeypatch.setattr(llama_cpp, "llama_vocab_is_eog", lambda vocab, token: False)
    clock = 10.0

    def iter_tokens():
        nonlocal clock
        for token in range(100):
            clock += 1
            yield token

    real_clock = time.perf_counter
    try:
        monkeypatch.setattr(module.time, "perf_counter", lambda: clock)
        with pytest.raises(PromptBudgetError):
            llama.generate("question", context_budget=12, max_tokens=8)
        samples = iter([(8, None), (0, "Critical resource condition")])
        result = llama.generate("question", context_budget=16, max_tokens=8, monitor=lambda: next(samples))
    finally:
        monkeypatch.setattr(module.time, "perf_counter", real_clock)
    assert result["completion_tokens"] == 1
    assert result["prompt_tokens"] == 8
    assert result["ttft_ms"] == 1000
    assert result["response"] == "partial"
    assert result["termination_reason"] == "Critical resource condition"
