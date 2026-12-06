"""Reciprocal Rank Fusion over a single committed corpus snapshot."""

from app.core.config import settings
from app.retrieval.bm25_index import search_postings
from app.retrieval.vector_index import search_vectors
from app.storage import manifest


def reciprocal_rank_fusion(ranked_lists, k=60, top_k=4):
    scores, metadata, matched_by = {}, {}, {}
    for name, chunks in ranked_lists.items():
        for rank, chunk in enumerate(chunks, start=1):
            key = chunk["chunk_id"]
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            matched_by.setdefault(key, []).append(name)
            metadata.setdefault(key, chunk)
    ranked = sorted(scores, key=lambda key: (-scores[key], key))[:top_k]
    return [{**metadata[key], "score": round(scores[key], 6), "retrievers": matched_by[key]} for key in ranked]


def hybrid_search(query, top_k=4, *, store=None, doc_id=None):
    store = store or manifest.default_store()
    with store.connect() as conn:
        lexical = search_postings(conn, query, min(settings.BM25_CANDIDATES, top_k * 2), doc_id)
        dense = search_vectors(conn, query, min(settings.VECTOR_CANDIDATES, top_k * 2), doc_id=doc_id)
        return reciprocal_rank_fusion({"bm25": lexical, "vector": dense}, settings.RRF_K, top_k)
