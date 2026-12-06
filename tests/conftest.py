"""
Shared test fixtures.

`isolated_storage` points the app at a throwaway SQLite/data directory so
tests never touch the real app/storage/manifest.db.

`fake_embeddings` additionally stubs out the embedding runtime with a
deterministic bag-of-words-style hash embedder, so vector/hybrid retrieval
tests don't require a real GGUF embedding model — they just need "similar
text -> similar vector", which this gives cheaply.
"""

import hashlib
import importlib

import numpy as np
import pytest


@pytest.fixture
def isolated_storage(tmp_path, monkeypatch):
    """Point the app at a throwaway storage/data dir for this test only."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path / "storage")
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path / "data")

    # Reload modules that cache DB_PATH / hold in-memory state at import time.
    from app.storage import manifest
    importlib.reload(manifest)
    manifest.init_db()

    from app.retrieval import bm25_index as bm25_module
    importlib.reload(bm25_module)

    from app.retrieval import vector_index as vector_module
    importlib.reload(vector_module)

    from app.ingestion import indexer
    importlib.reload(indexer)

    return {
        "manifest": manifest,
        "bm25_module": bm25_module,
        "vector_module": vector_module,
        "indexer": indexer,
    }


def _fake_embed(text: str, dim: int = 32) -> np.ndarray:
    """Deterministic hashing-based bag-of-words embedding — no real model needed."""
    vec = np.zeros(dim, dtype=np.float32)
    for word in text.lower().split():
        idx = int(hashlib.md5(word.encode()).hexdigest(), 16) % dim
        vec[idx] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


@pytest.fixture
def fake_embeddings(monkeypatch):
    """Stub the embedding model so ingestion/retrieval can compute vectors without a GGUF file."""
    from app.inference.embedding_runtime import embedding_runtime

    monkeypatch.setattr(embedding_runtime, "_model", "fake-loaded-marker")
    monkeypatch.setattr(embedding_runtime, "load", lambda: None)
    monkeypatch.setattr(embedding_runtime, "embed", _fake_embed)

    return embedding_runtime
