"""
End-to-end ingestion + BM25 retrieval tests.

Uses the `isolated_storage` fixture (see conftest.py) so tests never touch
the real app/storage/manifest.db or data/ folder. No embedding model is
stubbed here deliberately — these tests confirm BM25-only ingestion still
works cleanly when no embedding model is configured (graceful degradation).
"""

import pytest


def _write_txt(tmp_path, name: str, content: str):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_ingest_then_search_finds_relevant_chunk(tmp_path, isolated_storage):
    indexer = isolated_storage["indexer"]
    bm25_module = isolated_storage["bm25_module"]

    file_path = _write_txt(
        tmp_path,
        "notes.txt",
        "The quarterly revenue grew by twelve percent due to strong demand "
        "in the northeast region. Operating costs remained flat.",
    )

    result = indexer.ingest_file(file_path, chunk_size_words=20, overlap_words=5)
    assert result["status"] == "ingested"
    assert result["num_chunks"] >= 1
    assert result["embedded"] is False  # no embedding model configured in this test

    hits = bm25_module.bm25_index.search("quarterly revenue growth", top_k=3)
    assert len(hits) >= 1
    assert hits[0]["filename"] == "notes.txt"
    assert "revenue" in hits[0]["text"].lower()


def test_reingesting_identical_file_is_skipped(tmp_path, isolated_storage):
    indexer = isolated_storage["indexer"]

    file_path = _write_txt(tmp_path, "same.txt", "identical content here for testing")

    first = indexer.ingest_file(file_path)
    second = indexer.ingest_file(file_path)

    assert first["status"] == "ingested"
    assert second["status"] == "skipped_unchanged"
    assert second["doc_id"] == first["doc_id"]


def test_reingesting_changed_file_replaces_chunks(tmp_path, isolated_storage):
    indexer = isolated_storage["indexer"]
    manifest = isolated_storage["manifest"]

    file_path = _write_txt(tmp_path, "evolving.txt", "version one content")
    first = indexer.ingest_file(file_path)

    # Simulate the file changing on disk, then re-ingest under the same name.
    file_path.write_text("version two content is completely different now", encoding="utf-8")
    second = indexer.ingest_file(file_path, original_filename="evolving.txt")

    assert second["status"] == "reingested"
    assert second["doc_id"] == first["doc_id"]

    docs = manifest.list_documents()
    assert len(docs) == 1  # old doc was deleted, not left behind
    assert docs[0]["filename"] == "evolving.txt"


def test_empty_file_raises_value_error(tmp_path, isolated_storage):
    indexer = isolated_storage["indexer"]
    file_path = _write_txt(tmp_path, "empty.txt", "   ")

    with pytest.raises(ValueError):
        indexer.ingest_file(file_path)
