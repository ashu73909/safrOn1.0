from app.retrieval.hybrid import reciprocal_rank_fusion


def _chunk(chunk_id, text="text"):
    return {
        "chunk_id": chunk_id,
        "doc_id": "doc1",
        "filename": "f.txt",
        "page": None,
        "text": text,
        "score": 1.0,
    }


def test_rrf_favors_chunk_ranked_high_by_both_retrievers():
    bm25 = [_chunk("a"), _chunk("b"), _chunk("c")]
    vector = [_chunk("b"), _chunk("a"), _chunk("d")]

    merged = reciprocal_rank_fusion({"bm25": bm25, "vector": vector}, k=60, top_k=4)
    merged_ids = [m["chunk_id"] for m in merged]

    # "a" and "b" both appear near the top of both lists, so should outrank
    # "c"/"d" which only appear in one list each.
    assert set(merged_ids[:2]) == {"a", "b"}


def test_rrf_marks_which_retrievers_matched():
    bm25 = [_chunk("a")]
    vector = [_chunk("b")]

    merged = reciprocal_rank_fusion({"bm25": bm25, "vector": vector}, k=60, top_k=4)
    by_id = {m["chunk_id"]: m for m in merged}

    assert by_id["a"]["retrievers"] == ["bm25"]
    assert by_id["b"]["retrievers"] == ["vector"]


def test_rrf_chunk_found_by_both_lists_both_retrievers_listed():
    bm25 = [_chunk("a")]
    vector = [_chunk("a")]

    merged = reciprocal_rank_fusion({"bm25": bm25, "vector": vector}, k=60, top_k=4)

    assert len(merged) == 1
    assert set(merged[0]["retrievers"]) == {"bm25", "vector"}


def test_rrf_respects_top_k():
    bm25 = [_chunk(str(i)) for i in range(10)]
    merged = reciprocal_rank_fusion({"bm25": bm25}, k=60, top_k=3)
    assert len(merged) == 3


def test_rrf_handles_one_empty_list():
    bm25 = [_chunk("a"), _chunk("b")]
    merged = reciprocal_rank_fusion({"bm25": bm25, "vector": []}, k=60, top_k=4)
    assert [m["chunk_id"] for m in merged] == ["a", "b"]
