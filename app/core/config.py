"""
Central configuration for the safrOn1.0 on-device SLM assistant.

Everything the model runtime and routing logic needs lives here so that
later steps (adaptive routing, context compaction) have a single place
to read/tune from. Values can be overridden with environment variables
so the same code runs unchanged on a laptop today and on-device later.
"""

import os
from pathlib import Path

PROJECT_NAME = "safrOn1.0"


def _env_value(name: str) -> str | None:
    # Existing installations can migrate their configuration one key at a time.
    legacy_name = name.replace("SAFRON_", "LUMINIX_", 1)
    return os.environ.get(name, os.environ.get(legacy_name))


def _env_str(name: str, default: str) -> str:
    value = _env_value(name)
    return default if value is None else value


def _env_int(name: str, default: int) -> int:
    val = _env_value(name)
    return int(val) if val is not None else default


def _env_float(name: str, default: float) -> float:
    val = _env_value(name)
    return float(val) if val is not None else default


def _env_bool(name: str, default: bool) -> bool:
    val = _env_value(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


class Settings:
    # --- Paths ---
    PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
    MODELS_DIR: Path = Path(_env_str("SAFRON_MODELS_DIR", str(PROJECT_ROOT / "models")))
    DATA_DIR: Path = Path(_env_str("SAFRON_DATA_DIR", str(PROJECT_ROOT / "data")))
    STORAGE_DIR: Path = Path(_env_str("SAFRON_STORAGE_DIR", str(DATA_DIR / "safron")))

    # --- Model ---
    # Filename of the GGUF model placed in MODELS_DIR. Update this to match
    # whichever quantized Phi / Gemma / Qwen file you drop in models/.
    MODEL_FILENAME: str = _env_str("SAFRON_MODEL_FILENAME", "model.gguf")

    @property
    def MODEL_PATH(self) -> Path:
        return self.MODELS_DIR / self.MODEL_FILENAME

    # --- llama.cpp runtime params (chat model) ---
    N_CTX: int = _env_int("SAFRON_N_CTX", 4096)          # context window
    N_THREADS: int = _env_int("SAFRON_N_THREADS", min(4, os.cpu_count() or 4))
    N_GPU_LAYERS: int = _env_int("SAFRON_N_GPU_LAYERS", 0)  # 0 = CPU-only, safe default
    USE_MMAP: bool = True
    USE_MLOCK: bool = False

    # --- Embedding model (separate, small GGUF model for retrieval) ---
    # A MiniLM-class embedding model (~20-90MB GGUF) is plenty for on-device
    # semantic search and keeps memory low enough to sit alongside the chat
    # model on a mid-range phone. Swapping embedding models requires
    # re-ingesting documents, since old vectors won't be comparable.
    EMBEDDING_MODEL_FILENAME: str = _env_str(
        "SAFRON_EMBEDDING_MODEL_FILENAME", "embedding-model.gguf"
    )
    EMBEDDING_N_CTX: int = _env_int("SAFRON_EMBEDDING_N_CTX", 512)
    EMBEDDING_N_THREADS: int = _env_int(
        "SAFRON_EMBEDDING_N_THREADS", min(4, os.cpu_count() or 4)
    )

    @property
    def EMBEDDING_MODEL_PATH(self) -> Path:
        return self.MODELS_DIR / self.EMBEDDING_MODEL_FILENAME

    # --- Hybrid retrieval ---
    RRF_K: int = _env_int("SAFRON_RRF_K", 60)               # standard RRF constant
    BM25_CANDIDATES: int = _env_int("SAFRON_BM25_CANDIDATES", 20)   # pre-merge pool size
    VECTOR_CANDIDATES: int = _env_int("SAFRON_VECTOR_CANDIDATES", 20)

    # --- Adaptive inference routing ---
    # Initial research thresholds. Calibrate against measurements before changing them.
    RAM_LOW_THRESHOLD_MB: float = _env_float("SAFRON_RAM_LOW_THRESHOLD_MB", 800.0)
    BATTERY_LOW_THRESHOLD_PERCENT: float = _env_float(
        "SAFRON_BATTERY_LOW_THRESHOLD_PERCENT", 15.0
    )
    THERMAL_WARM_C: float = _env_float("SAFRON_THERMAL_WARM_C", 65.0)
    THERMAL_HOT_C: float = _env_float("SAFRON_THERMAL_HOT_C", 80.0)
    THERMAL_CRITICAL_C: float = _env_float("SAFRON_THERMAL_CRITICAL_C", 92.0)
    RAM_GREEN_THRESHOLD_MB = _env_float("SAFRON_RAM_GREEN_THRESHOLD_MB", 1500)
    RAM_CRITICAL_THRESHOLD_MB = _env_float("SAFRON_RAM_CRITICAL_THRESHOLD_MB", 450)
    RAM_REFUSAL_MB = _env_float("SAFRON_RAM_REFUSAL_MB", 256)
    RAM_RECOVERY_MARGIN_MB = _env_float("SAFRON_RAM_RECOVERY_MARGIN_MB", 200)
    BATTERY_RECOVERY_MARGIN = _env_float("SAFRON_BATTERY_RECOVERY_MARGIN", 5)
    ROUTER_SAMPLE_SECONDS = _env_float("SAFRON_ROUTER_SAMPLE_SECONDS", 10)
    ROUTER_RECOVERY_SAMPLES = _env_int("SAFRON_ROUTER_RECOVERY_SAMPLES", 3)

    GREEN_CONTEXT = _env_int("SAFRON_GREEN_CONTEXT", 4096)
    GREEN_TOP_K = _env_int("SAFRON_GREEN_TOP_K", 8)
    GREEN_OUTPUT = _env_int("SAFRON_GREEN_OUTPUT", 384)
    BALANCED_CONTEXT = _env_int("SAFRON_BALANCED_CONTEXT", 3072)
    BALANCED_TOP_K = _env_int("SAFRON_BALANCED_TOP_K", 6)
    BALANCED_OUTPUT = _env_int("SAFRON_BALANCED_OUTPUT", 256)
    CONSTRAINED_CONTEXT = _env_int("SAFRON_CONSTRAINED_CONTEXT", 2048)
    CONSTRAINED_TOP_K = _env_int("SAFRON_CONSTRAINED_TOP_K", 4)
    CONSTRAINED_OUTPUT = _env_int("SAFRON_CONSTRAINED_OUTPUT", 192)
    CRITICAL_CONTEXT = _env_int("SAFRON_CRITICAL_CONTEXT", 1024)
    CRITICAL_TOP_K = _env_int("SAFRON_CRITICAL_TOP_K", 2)
    CRITICAL_OUTPUT = _env_int("SAFRON_CRITICAL_OUTPUT", 96)

    # top_k=1 was the original default, but real-world testing showed it
    # actively causes hallucination on multi-part questions (e.g. "what are
    # the four stages?") — with only one chunk to work from, the model
    # would pad out a forced N-item answer using unrelated content rather
    # than admitting it only had partial information. 2 chunks meaningfully
    # reduces that failure mode at a small extra retrieval/context cost.
    FAST_PATH_TOP_K: int = _env_int("SAFRON_FAST_PATH_TOP_K", 2)
    # 320 rather than a smaller number: even with reasoning suppression
    # below, compliance isn't guaranteed — some models still emit a <think>
    # pass some of the time despite being told not to. This budget gives
    # enough headroom to survive an occasional stray reasoning pass without
    # the whole response being swallowed before an answer starts.
    FAST_PATH_MAX_TOKENS: int = _env_int("SAFRON_FAST_PATH_MAX_TOKENS", 320)

    # Reasoning models (Qwen3-style, DeepSeek-R1 distills, etc.) spend part
    # of their token budget on a <think> pass before answering. On the fast
    # path that budget is already tight, so by default the router asks the
    # model to skip reasoning entirely — that's exactly the kind of costly
    # step "fast" is meant to avoid, not just a workaround for truncation.
    FAST_PATH_SUPPRESS_REASONING: bool = _env_bool("SAFRON_FAST_PATH_SUPPRESS_REASONING", True)

    # --- Context compaction for long sessions ---
    # Trigger compaction at a fraction of the context window rather than
    # every turn — recomputing a summary constantly wastes battery for
    # little benefit. When triggered, everything except the most recent
    # CONTEXT_RECENT_TURNS_KEEP messages gets folded into a rolling summary.
    CONTEXT_COMPACTION_TRIGGER_RATIO: float = _env_float(
        "SAFRON_CONTEXT_COMPACTION_TRIGGER_RATIO", 0.7
    )
    CONTEXT_RECENT_TURNS_KEEP: int = _env_int("SAFRON_CONTEXT_RECENT_TURNS_KEEP", 4)
    CONTEXT_SUMMARY_MAX_TOKENS: int = _env_int("SAFRON_CONTEXT_SUMMARY_MAX_TOKENS", 150)
    CONTEXT_SUMMARY_TEMPERATURE: float = _env_float("SAFRON_CONTEXT_SUMMARY_TEMPERATURE", 0.3)

    # --- Generation defaults (overridable per-request) ---
    # 384 rather than a smaller default: reasoning-capable models spend
    # part of their budget on a <think> pass even on the standard path
    # (where, unlike fast path, that reasoning is deliberately allowed —
    # see FAST_PATH_SUPPRESS_REASONING). Too small a budget here means the
    # model runs out mid-thought before ever producing an answer.
    DEFAULT_MAX_TOKENS: int = _env_int("SAFRON_MAX_TOKENS", 384)
    DEFAULT_TEMPERATURE: float = _env_float("SAFRON_TEMPERATURE", 0.7)
    DEFAULT_TOP_P: float = _env_float("SAFRON_TOP_P", 0.9)
    DEFAULT_TOP_K: int = _env_int("SAFRON_TOP_K", 40)
    DEFAULT_REPEAT_PENALTY: float = _env_float("SAFRON_REPEAT_PENALTY", 1.1)

    # System prompt used when the caller doesn't supply one.
    DEFAULT_SYSTEM_PROMPT: str = (
        "You are a helpful, concise on-device assistant. "
        "Answer directly. If you don't know, say so."
    )

    # --- Server ---
    HOST: str = _env_str("SAFRON_HOST", "0.0.0.0")
    PORT: int = _env_int("SAFRON_PORT", 8000)


settings = Settings()
