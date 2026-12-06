"""Exact cosine over persistent identifier-addressable vectors."""

import heapq

import numpy as np

from app.inference.embedding_runtime import embedding_runtime
from app.retrieval.bm25_index import source_rows
from app.storage import manifest


def search_vectors(conn, query, top_k, embedder=embedding_runtime, doc_id=None):
    if not embedder.is_loaded:
        try:
            embedder.load()
        except FileNotFoundError:
            return []
    prefix = embedder.fingerprint() + "|"
    rows = conn.execute(
        "SELECT v.hash,v.vector,v.dim FROM vectors v WHERE substr(v.fingerprint,1,?)=? "
        "AND EXISTS (SELECT 1 FROM chunks c WHERE c.hash=v.hash "
        "AND v.fingerprint=? || c.chunk_config AND (? IS NULL OR c.doc_id=?)) "
        "ORDER BY v.hash,v.fingerprint", (len(prefix), prefix, prefix, doc_id, doc_id),
    )
    first = rows.fetchone()
    if first is None:
        return []
    query_vector = embedder.embed(query)

    def scores():
        from itertools import chain
        previous = None
        for row in chain((first,), rows):
            if row["hash"] == previous or row["dim"] != query_vector.size:
                continue
            previous = row["hash"]
            yield row["hash"], float(np.dot(np.frombuffer(row["vector"], dtype="<f4"), query_vector))

    ranked = heapq.nsmallest(top_k, scores(), key=lambda hit: (-hit[1], hit[0]))
    return source_rows(conn, ranked, doc_id)


class VectorIndex:
    def search(self, query, top_k=4, doc_id=None):
        with manifest.default_store().connect() as conn:
            return search_vectors(conn, query, top_k, doc_id=doc_id)


vector_index = VectorIndex()
