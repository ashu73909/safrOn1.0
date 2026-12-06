"""Serialized GGUF embedding runtime and model/format provenance."""

import hashlib
from threading import RLock

import numpy as np

from app.core.config import settings


class EmbeddingModelNotLoadedError(RuntimeError):
    pass


def model_metadata(model):
    if model is None or not hasattr(model, "metadata"):
        return None
    meta = model.metadata
    arch = meta.get("general.architecture")
    return {
        "name": meta.get("general.name"), "architecture": arch,
        "file_type": meta.get("general.file_type"),
        "training_context": meta.get(f"{arch}.context_length"),
        "embedding_dimensions": meta.get(f"{arch}.embedding_length"),
        "pooling": meta.get(f"{arch}.pooling_type"),
    }


class EmbeddingRuntime:
    def __init__(self):
        self._model = None
        self._fingerprint = None
        self._lock = RLock()

    @property
    def path(self):
        return settings.EMBEDDING_MODEL_PATH

    def load(self):
        with self._lock:
            if self._model is not None:
                return
            if not self.path.is_file():
                raise FileNotFoundError(f"No embedding GGUF found at '{self.path}'.")
            from llama_cpp import Llama, __version__
            from app.storage.manifest import NORMALIZATION, VECTOR_FORMAT

            with self.path.open("rb") as model_file:
                file_hash = hashlib.file_digest(model_file, "sha256").hexdigest()
            self._model = Llama(
                model_path=str(self.path), n_ctx=settings.EMBEDDING_N_CTX,
                n_threads=settings.EMBEDDING_N_THREADS, embedding=True, verbose=False,
            )
            self._fingerprint = (
                f"sha256:{file_hash}:{NORMALIZATION}:{VECTOR_FORMAT}:"
                f"llama-cpp-python-{__version__}:ctx{settings.EMBEDDING_N_CTX}"
            )

    @property
    def is_loaded(self):
        return self._model is not None

    @property
    def metadata(self):
        return model_metadata(self._model)

    def fingerprint(self):
        return self._fingerprint or "unversioned-injected-embedder"

    def embed(self, text):
        with self._lock:
            if self._model is None:
                raise EmbeddingModelNotLoadedError("Load the embedding model before embedding text.")
            raw = self._model.embed(text, truncate=True)
            vec = np.asarray(raw, dtype=np.float32)
            if vec.ndim == 2:
                vec = vec.mean(axis=0)
            norm = np.linalg.norm(vec)
            return vec / norm if norm else vec


embedding_runtime = EmbeddingRuntime()
