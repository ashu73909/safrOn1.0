"""Parse uploads before opening the atomic index mutation."""

import time
from pathlib import Path

from app.inference.embedding_runtime import embedding_runtime
from app.ingestion.chunker import chunk_text
from app.ingestion.parser import parse_file
from app.storage import manifest


def ingest_file(file_path: Path, original_filename=None, chunk_size_words=300,
                overlap_words=50, *, store=None, doc_id=None, preserve_source=False):
    store = store or manifest.default_store()
    started = time.perf_counter()
    filename = original_filename or file_path.name
    try:
        pages = parse_file(file_path)
        chunks = chunk_text(pages, chunk_size_words, overlap_words)
        if not chunks:
            raise ValueError(f"No extractable text found in '{filename}'.")
        parse_ms = (time.perf_counter() - started) * 1000
        file_hash = manifest.compute_file_hash(file_path)
    except Exception as exc:
        store.record("index", {"status": "failed", "filename": filename, "error": str(exc),
                               "total_ms": (time.perf_counter() - started) * 1000})
        raise
    return store.update(
        filename, file_hash, file_path.suffix.lower().lstrip("."), chunks,
        f"words-v1:{chunk_size_words}:{overlap_words}", embedding_runtime,
        doc_id=doc_id, parse_ms=parse_ms, started=started,
        raw_source=file_path.read_bytes() if preserve_source else None,
    )
