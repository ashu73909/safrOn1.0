"""
Chunking with overlap.

Word-count based rather than tokenizer-based — good enough for BM25/embedding
purposes and avoids pulling in a tokenizer dependency at the ingestion stage.
Chunks are built per-page so page numbers stay accurate; overlap is applied
within each page's word stream.
"""

from typing import List, Optional, Tuple, TypedDict


class Chunk(TypedDict):
    chunk_index: int
    page: Optional[int]
    text: str


def chunk_text(
    pages: List[Tuple[Optional[int], str]],
    chunk_size_words: int = 300,
    overlap_words: int = 50,
) -> List[Chunk]:
    if overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must be smaller than chunk_size_words")

    chunks: List[Chunk] = []
    chunk_index = 0

    for page_num, text in pages:
        words = text.split()
        if not words:
            continue

        start = 0
        while start < len(words):
            end = min(start + chunk_size_words, len(words))
            chunk_words = words[start:end]
            chunks.append(
                {
                    "chunk_index": chunk_index,
                    "page": page_num,
                    "text": " ".join(chunk_words),
                }
            )
            chunk_index += 1

            if end == len(words):
                break
            start = end - overlap_words  # step forward, keeping the overlap

    return chunks
