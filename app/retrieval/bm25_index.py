"""BM25 over transactional postings with exact query-term document frequencies."""

import math
from collections import Counter, defaultdict
from typing import List, TypedDict, Optional

from app.storage import manifest


class RetrievedChunk(TypedDict):
    chunk_id: str
    doc_id: str
    filename: str
    page: Optional[int]
    text: str
    score: float


def source_rows(conn, ranked, doc_id=None):
    results = []
    for content_hash, score in ranked:
        row = conn.execute(
            "SELECT c.hash AS chunk_id,c.doc_id,d.filename,c.page,c.text "
            "FROM chunks c JOIN documents d ON d.doc_id=c.doc_id "
            "WHERE c.hash=? AND (? IS NULL OR c.doc_id=?) "
            "ORDER BY d.filename COLLATE BINARY, c.chunk_index, c.doc_id LIMIT 1",
            (content_hash, doc_id, doc_id),
        ).fetchone()
        if row:
            results.append({**dict(row), "score": round(float(score), 6)})
    return results


def search_postings(conn, query, top_k, doc_id=None):
    stats = dict(conn.execute("SELECT key,value FROM meta WHERE key IN ('lex_count','lex_length')"))
    size = stats["lex_count"]
    if not size:
        return []
    avg_length = stats["lex_length"] / size or 1
    scores = defaultdict(float)
    for term, weight in sorted(Counter(manifest.tokenize(query)).items()):
        matches = conn.execute(
            "SELECT p.hash,p.frequency,c.length FROM postings p JOIN content c ON c.hash=p.hash "
            "WHERE p.term=?", (term,),
        ).fetchall()
        if not matches:
            continue
        idf = math.log1p((size - len(matches) + 0.5) / (len(matches) + 0.5))
        for row in matches:
            frequency = row["frequency"]
            denominator = frequency + 1.5 * (0.25 + 0.75 * row["length"] / avg_length)
            scores[row["hash"]] += weight * idf * frequency * 2.5 / denominator
    if doc_id:
        present = {row[0] for row in conn.execute("SELECT hash FROM chunks WHERE doc_id=?", (doc_id,))}
        scores = {key: score for key, score in scores.items() if key in present}
    ranked = sorted(scores.items(), key=lambda hit: (-hit[1], hit[0]))[:top_k]
    return source_rows(conn, ranked, doc_id)


class BM25Index:
    def search(self, query: str, top_k: int = 4, doc_id=None) -> List[RetrievedChunk]:
        with manifest.default_store().connect() as conn:
            return search_postings(conn, query, top_k, doc_id)


bm25_index = BM25Index()
