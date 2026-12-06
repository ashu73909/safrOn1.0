"""
Vector index + hybrid retrieval tests, using the `fake_embeddings` fixture
(deterministic hash-based embedder) so no real GGUF embedding model is
needed to verify the pipeline mechanics: storage, incremental updates,
cosine search, and RRF merging against BM25.
"""


def _write_txt(tmp_path, name: str, content: str):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_ingest_computes_and_stores_embeddings(tmp_path, isolated_storage, fake_embeddings):
    indexer = isolated_storage["indexer"]
    manifest = isolated_storage["manifest"]

    file_path = _write_txt(tmp_path, "doc.txt", "alpha beta gamma delta")
    result = indexer.ingest_file(file_path, chunk_size_words=20, overlap_words=5)

    assert result["embedded"] is True

    rows = manifest.list_embeddings()
    assert len(rows) == result["num_chunks"]
    assert rows[0]["dim"] == 32  # matches the fake embedder's dimension


def test_vector_search_finds_lexically_similar_chunk(tmp_path, isolated_storage, fake_embeddings):
    indexer = isolated_storage["indexer"]
    vector_module = isolated_storage["vector_module"]

    file_a = tmp_path / "a.txt"
    file_a.write_text("solar panels convert sunlight into electricity", encoding="utf-8")
    indexer.ingest_file(file_a, original_filename="solar.txt")

    file_b = tmp_path / "b.txt"
    file_b.write_text("municipal budgets require careful annual planning", encoding="utf-8")
    indexer.ingest_file(file_b, original_filename="budget.txt")

    hits = vector_module.vector_index.search("sunlight electricity solar", top_k=2)
    assert len(hits) >= 1
    assert hits[0]["filename"] == "solar.txt"


def test_vector_index_updates_incrementally_on_new_ingest(tmp_path, isolated_storage, fake_embeddings):
    indexer = isolated_storage["indexer"]
    vector_module = isolated_storage["vector_module"]
    manifest = isolated_storage["manifest"]

    file_a = tmp_path / "a.txt"
    file_a.write_text("first document about cooking recipes", encoding="utf-8")
    indexer.ingest_file(file_a, original_filename="recipes.txt")

    # Prime the in-memory cache at version 1.
    vector_module.vector_index.search("cooking recipes", top_k=5)
    version_after_first = manifest.get_corpus_version()

    file_b = tmp_path / "b.txt"
    file_b.write_text("second document about gardening tips", encoding="utf-8")
    indexer.ingest_file(file_b, original_filename="gardening.txt")

    assert manifest.get_corpus_version() > version_after_first

    hits = vector_module.vector_index.search("gardening tips", top_k=5)
    filenames = {h["filename"] for h in hits}
    assert "gardening.txt" in filenames  # newly ingested doc is searchable without restart


def test_hybrid_search_merges_bm25_and_vector(tmp_path, isolated_storage, fake_embeddings):
    indexer = isolated_storage["indexer"]

    file_a = tmp_path / "a.txt"
    file_a.write_text(
        "The transformer architecture uses self-attention layers for sequence modeling.",
        encoding="utf-8",
    )
    indexer.ingest_file(file_a, original_filename="transformers.txt")

    file_b = tmp_path / "b.txt"
    file_b.write_text(
        "Quarterly tax filings are due at the end of each fiscal period.",
        encoding="utf-8",
    )
    indexer.ingest_file(file_b, original_filename="taxes.txt")

    from app.retrieval.hybrid import hybrid_search

    results = hybrid_search("self-attention transformer sequence", top_k=2)
    assert len(results) >= 1
    assert results[0]["filename"] == "transformers.txt"
    assert "retrievers" in results[0]


def test_vector_search_returns_empty_without_embedding_model(tmp_path, isolated_storage):
    """No fake_embeddings fixture here — confirms graceful degradation."""
    indexer = isolated_storage["indexer"]
    vector_module = isolated_storage["vector_module"]

    file_a = tmp_path / "a.txt"
    file_a.write_text("some content without any embedding model available", encoding="utf-8")
    result = indexer.ingest_file(file_a)

    assert result["embedded"] is False
    assert vector_module.vector_index.search("some content", top_k=3) == []
