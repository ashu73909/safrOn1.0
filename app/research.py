"""Reproducible benchmark workloads using the same index and inference paths as chat."""

import math
import os
import platform
import random
import statistics
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import psutil

from app.api.chat import _safe, run_inference
from app.core.config import settings
from app.core.device_state import DeviceState, ThermalState, device_state_provider
from app.inference.embedding_runtime import embedding_runtime
from app.inference.llama_runtime import runtime
from app.inference.router import ResourceRouter, TIERS, decision_for
from app.ingestion.indexer import ingest_file
from app.models.schemas import ChatRequest
from app.retrieval.bm25_index import search_postings
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.vector_index import search_vectors
from app.storage.manifest import IndexStore, default_store, tokenize

FACTS = (
    ("What color is the survey beacon at Alder Station?", "violet",
     "The survey beacon at Alder Station is violet. Its calibration log records the beacon color."),
    ("Which metal forms the cooling fins at Birch Observatory?", "copper",
     "Copper forms the cooling fins at Birch Observatory. The observatory uses copper for heat transfer."),
    ("What is the inspection weekday for Cedar Bridge?", "Thursday",
     "Cedar Bridge is inspected on Thursday. Thursday is the maintenance team's weekly inspection day."),
    ("What is the capacity in liters of the reservoir at Elm Garden?", "720",
     "The reservoir at Elm Garden holds 720 liters. Its capacity was verified by the irrigation team."),
    ("What grain is stored inside the silo at Fir Farm?", "barley",
     "The silo at Fir Farm contains barley. The grain is logged as barley in the harvest inventory."),
    ("Which river passes the Hemlock sampling point?", "Silver",
     "The Silver River passes the Hemlock sampling point. Staff sample the Silver River twice a year."),
)

PROFILES = {
    "healthy": (3800, 85, ThermalState.NORMAL),
    "battery": (3800, 12, ThermalState.NORMAL),
    "thermal": (3800, 85, ThermalState.HOT),
    "memory": (650, 85, ThermalState.NORMAL),
    "critical": (350, 6, ThermalState.HOT),
}
CHUNK_WORDS = 96


def observation(profile):
    ram, battery, thermal = PROFILES[profile]
    return DeviceState(ram, 8192, 0, battery, False, thermal, origin="Simulated resource input")


def _corpus(size):
    topics = ("moss growth on trail posts", "clay tiles on storage sheds",
              "rail schedule notices", "lamp maintenance", "pump inspection",
              "soil moisture sensors", "safety equipment inventory", "coastal wind speeds")
    common = ("The staff filed the original measurement with the site records. "
              "This entry is retained for calibration, annual review and field handover. "
              "The survey team confirmed the observation during its scheduled visit.")
    chunks = []
    for index in range(size):
        fact = FACTS[index][2] if index < len(FACTS) else f"Field team monitored {topics[index % len(topics)]}."
        words = f"Survey record {index:03}. {fact} {common} {common} {common}".split()
        chunks.append(" ".join(words[:CHUNK_WORDS]))
    return chunks


def _write(path, corpus):
    path.write_text("\n".join(corpus), encoding="utf-8")


def _load(store, path):
    return ingest_file(path, chunk_size_words=CHUNK_WORDS, overlap_words=0, store=store)


def _environment():
    cpu = platform.processor() or platform.machine()
    try:
        info = Path("/proc/cpuinfo").read_text()
        cpu = next(line.split(":", 1)[1].strip() for line in info.splitlines() if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"os": platform.platform(), "cpu": cpu, "logical_cpus": os.cpu_count(),
            "runtime_memory": asdict(device_state_provider.get_state()),
            "inference_threads": settings.N_THREADS, "embedding_threads": settings.EMBEDDING_N_THREADS,
            "chat_model": runtime.metadata, "embedding_model": embedding_runtime.metadata,
            "embedding_fingerprint": embedding_runtime.fingerprint(),
            "llama_cpp_python": __import__("llama_cpp").__version__,
            "physical_context": runtime.physical_context}


def _quality(results, relevant):
    rank = next((index for index, hit in enumerate(results[:10], 1) if hit["chunk_id"] == relevant), None)
    return {"recall_at_10": float(rank is not None), "mrr_at_10": 1 / rank if rank else 0,
            "ndcg_at_10": 1 / math.log2(rank + 1) if rank else 0}


def _evaluate(store, doc_id):
    labels = store.chunks(doc_id)
    results = []
    with store.connect() as conn:
        for index, (question, _, _) in enumerate(FACTS):
            start = time.perf_counter()
            bm25 = search_postings(conn, question, 20)
            lexical_ms = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            dense = search_vectors(conn, question, 20)
            dense_ms = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            hybrid = reciprocal_rank_fusion({"bm25": bm25, "vector": dense}, settings.RRF_K, 10)
            hybrid_ms = (time.perf_counter() - start) * 1000 + dense_ms + lexical_ms
            rows = {}
            for mode, hits, duration in (("bm25", bm25, lexical_ms), ("dense", dense, dense_ms),
                                          ("hybrid", hybrid, hybrid_ms)):
                rows[mode] = {
                    **_quality(hits, labels[index]["hash"]), "query_ms": duration,
                    "ranking": [[hit["chunk_id"], hit["score"]] for hit in hits[:10]],
                }
            results.append({"question": question, "relevant_hash": labels[index]["hash"], "retrievers": rows})
    return results


def summarize(values):
    return {"mean": statistics.mean(values), "median": statistics.median(values),
            "sd": statistics.stdev(values) if len(values) > 1 else None, "n": len(values)}


def index_experiment(size=20, fraction=0.10, seed=42, repetitions=1, mutation="modify"):
    embedding_runtime.load()
    corpus = _corpus(size)
    change_count = max(1, round(size * fraction))
    runs = []
    for repetition in range(repetitions):
        revision = corpus.copy()
        indices = sorted(random.Random(seed + repetition).sample(range(size), change_count))
        for position in indices:
            words = revision[position].split()
            words[-2] = "recalibrated"
            revision[position] = " ".join(words)
        with TemporaryDirectory(prefix="safron-bench-a-") as temp:
            root = Path(temp)
            source = root / "field-survey.txt"
            incremental, full = IndexStore(root / "incremental.db"), IndexStore(root / "full.db")
            incremental.initialize()
            full.initialize()
            _write(source, corpus)
            initial = _load(incremental, source)
            auxiliary = {}
            if mutation == "mixed":
                alias = root / "duplicate.txt"
                _write(alias, corpus[:1])
                duplicate = _load(incremental, alias)
                auxiliary["duplicate"] = duplicate["metrics"]
                auxiliary["rename"] = incremental.rename(duplicate["doc_id"], "reference-copy.txt")
                auxiliary["delete"] = incremental.delete(duplicate["doc_id"])
                revision.pop()
                revision.extend(_corpus(size + 2)[size:])
            _write(source, revision)
            stores = (incremental, full) if repetition % 2 == 0 else (full, incremental)
            results = {db: _load(db, source) for db in stores}
            inc, rebuild = results[incremental]["metrics"], results[full]["metrics"]
            qa = _evaluate(incremental, results[incremental]["doc_id"])
            baseline_qa = _evaluate(full, results[full]["doc_id"])
            equivalent = all(a["retrievers"]["hybrid"]["ranking"] == b["retrievers"]["hybrid"]["ranking"]
                             for a, b in zip(qa, baseline_qa))
            denom = rebuild["embedded_chunks"]
            aggregates = {
                mode: {metric: statistics.mean(row["retrievers"][mode][metric] for row in qa)
                       for metric in ("recall_at_10", "mrr_at_10", "ndcg_at_10", "query_ms")}
                for mode in ("bm25", "dense", "hybrid")
            }
            runs.append({
                "repetition": repetition + 1, "order": ["incremental" if db is incremental else "full" for db in stores],
                "initial_ms": initial["metrics"]["total_ms"], "incremental": inc, "full": rebuild,
                "actual_changed_fraction": max(inc["new_content_hashes"], inc["removed_content_hashes"]) /
                max(inc["corpus_chunks_before"], inc["corpus_chunks_after"]),
                "embedding_work_avoided_percent": (denom - inc["embedded_chunks"]) / denom * 100 if denom else None,
                "speedup": rebuild["total_ms"] / inc["total_ms"] if inc["total_ms"] > 0 else None,
                "ranking_equivalent": equivalent, "retrieval_metrics": aggregates,
                "queries": qa, "full_queries": baseline_qa, "auxiliary_operations": auxiliary,
            })
    result = {
        "track": "index", "measurement": "measured", "dataset": "Synthetic labelled field survey v1",
        "sample_count": repetitions, "query_count": len(FACTS), "size": size,
        "seed": seed, "requested_fraction": fraction, "mutation": mutation,
        "environment": _environment(), "runs": runs,
        "speedup_stats": summarize([run["speedup"] for run in runs]),
        "method": "Warm model. Wall time includes file parsing, diff, embedding, index writes and commit. "
                  "Initial corpus creation is excluded. Full rebuild starts with an empty database.",
        "limit": "Six authored, binary-relevance queries on a synthetic corpus. No energy or public QA measurements.",
    }
    default_store().record("experiment", result)
    return result


def trace(initial=None):
    elapsed = 0.0
    clock = lambda: elapsed
    hysteretic, immediate = ResourceRouter(clock), ResourceRouter(clock, hysteresis=False)
    rows = []
    inputs = [(0, observation("healthy"), "Healthy"),
              (5, initial or observation("battery"), "Resource pressure")]
    # The threshold-crossing pair makes differences in transition frequency observable.
    if initial is None or initial.thermal_state == ThermalState.NORMAL and initial.battery_percent == 12:
        inputs.extend([(10, replace(observation("healthy"), battery_percent=16), "Just above battery threshold"),
                       (15, observation("battery"), "Battery dips again")])
    inputs.extend((20 + i * settings.ROUTER_SAMPLE_SECONDS, observation("healthy"), "Safe recovery sample")
                  for i in range(settings.ROUTER_RECOVERY_SAMPLES * (len(TIERS) - 1)))
    for elapsed, sample, label in inputs:
        sample.sampled_at = elapsed
        routed, raw = hysteretic.observe(sample), immediate.observe(sample)
        rows.append({"seconds": elapsed, "sample": asdict(sample), "label": label,
                     "decision": asdict(routed), "threshold_only": raw.tier})
    return {"measurement": "accelerated simulated observations", "timeline": rows,
            "hysteretic_transitions": len(hysteretic.history()["transitions"]),
            "threshold_only_transitions": len(immediate.history()["transitions"])}


def _answer_score(answer, expected):
    return int(tokenize(answer) == tokenize(expected)) if expected is not None else None


def inference_experiment(profile="battery", prompt=None, simulated=None, repetitions=1, seed=42,
                         warmup=0, ablation="all"):
    if not runtime.is_loaded:
        raise ValueError("Load the local chat model before running the inference experiment.")
    embedding_runtime.load()
    question, expected, _ = FACTS[0]
    if prompt and prompt.strip() != question:
        question, expected = prompt.strip(), None
    sample = simulated or observation(profile)
    signals = (ablation,) if ablation in {"memory", "battery", "thermal"} else ("memory", "battery", "thermal")
    policy = ResourceRouter(hysteresis=ablation != "no_hysteresis", signals=signals)
    adaptive = policy.observe(sample)
    fixed = replace(decision_for(0), suppress_reasoning=True)
    adaptive = replace(adaptive, suppress_reasoning=True)
    if ablation in {"context", "retrieval", "output"}:
        adaptive = replace(adaptive, context=adaptive.context if ablation == "context" else fixed.context,
                           top_k=adaptive.top_k if ablation == "retrieval" else fixed.top_k,
                           max_tokens=adaptive.max_tokens if ablation == "output" else fixed.max_tokens)
    request = ChatRequest(prompt=question, temperature=0, system_prompt=(
        "Use the provided evidence. For field-survey questions, reply with just the value, with no explanation."
    ))
    _safe(device_state_provider.get_state(), fixed=True)
    runs = []
    with TemporaryDirectory(prefix="safron-bench-b-") as temp:
        root = Path(temp)
        path = root / "field-survey.txt"
        store = IndexStore(root / "inference.db")
        store.initialize()
        _write(path, _corpus(20))
        _load(store, path)
        for index in range(warmup + repetitions):
            order = ["fixed", "adaptive"] if index % 2 == 0 else ["adaptive", "fixed"]
            comparison = {"order": order}
            for name in order:
                live = device_state_provider.get_state()
                _safe(live, fixed=name == "fixed")
                selection = fixed if name == "fixed" else adaptive
                result = run_inference(request, selection, live, store=store, experimental=True, seed=seed + index)
                for key in ("routing", "compaction"):
                    result[key] = result[key].model_dump()
                result["sources"] = [source.model_dump() for source in result["sources"]]
                result["exact_match"] = _answer_score(result["response"], expected)
                if expected is not None:
                    predicted_tokens, target_tokens = tokenize(result["response"]), tokenize(expected)
                    common = Counter(predicted_tokens) & Counter(target_tokens)
                    result["answer_token_f1"] = 2 * sum(common.values()) / (len(predicted_tokens) + len(target_tokens))
                comparison[name] = result
            if index >= warmup:
                runs.append(comparison)
    differences = [run["fixed"]["end_to_end_ms"] - run["adaptive"]["end_to_end_ms"] for run in runs]
    stats = summarize(differences)
    if len(differences) >= 2:
        rng = random.Random(seed)
        bootstrap = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(1000))
        stats["paired_bootstrap_95_ci_ms"] = [bootstrap[25], bootstrap[974]]
    result = {
        "track": "inference", "measurement": "measured inference / simulated resource input",
        "profile": "custom" if simulated else profile, "state": asdict(sample), "dataset": "Synthetic labelled field survey v1",
        "seed": seed, "sample_count": repetitions, "warmup_pairs": warmup, "ablation": ablation,
        "question": question, "reference_answer": expected, "environment": _environment(),
        "runs": runs, "wall_time_difference_ms": stats, "trace": trace(simulated or (None if profile == "battery" else sample)),
        "method": "Same question, corpus, CPU model, no-thinking template and greedy decoding. "
                  "Order alternates. The KV prefix is reset for each run. TTFT is measured before the first generated token.",
        "limit": "Simulated battery, temperature and RAM feed the policy. Actual runtime stays under real safety limits. "
                 "Sampled process RSS includes prior allocations. Energy and physical device stress are unmeasured.",
    }
    default_store().record("experiment", result)
    return result
