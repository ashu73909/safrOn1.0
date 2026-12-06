"""Formats retrieved chunks into a compact context block for the SLM prompt."""

from typing import List

from app.retrieval.bm25_index import RetrievedChunk

# Small/quantized instruct models often have a strong learned reflex to say
# "I don't have access to files or the internet" — a reasonable default,
# but wrong once real context has actually been retrieved and placed in
# the prompt. This system-level instruction counters that reflex directly;
# it's only appended when at least one chunk was actually retrieved (see
# chat.py), so it's never misleading in the genuine no-context case.
RAG_GROUNDING_INSTRUCTION = (
    "You have been given real excerpts from the user's own uploaded "
    "documents below, under \"Context\". This is not external or internet "
    "content — it was retrieved from files the user uploaded to this app. "
    "Treat it as information you have direct access to. Never say you "
    "lack access to documents or files when context is provided below. "
    "If the context only partially answers the question, say what's "
    "missing rather than denying access to the document entirely."
)


def build_context_block(chunks: List[RetrievedChunk]) -> str:
    """
    Renders retrieved chunks as labeled, numbered sources so the model can
    (loosely) attribute its answer, e.g.:

        [1] (report.pdf, p.3)
        <chunk text>

        [2] (notes.md)
        <chunk text>
    """
    if not chunks:
        return ""

    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        location = f"{chunk['filename']}, p.{chunk['page']}" if chunk["page"] else chunk["filename"]
        blocks.append(f"[{i}] ({location})\n{chunk['text']}")

    return "\n\n".join(blocks)


def build_augmented_prompt(user_prompt: str, context_block: str) -> str:
    """Wraps the user's question with retrieved context, kept short and direct."""
    if not context_block:
        return user_prompt

    return (
        "Use the following context to answer the question. "
        "Only state facts that are explicitly present in the context below — "
        "never invent, infer, or borrow details from unrelated parts of the "
        "context to fill out an answer (e.g. if asked for a list of items "
        "and the context only supports some of them, list only those and "
        "say what's missing, rather than padding the list with unrelated "
        "content). If the context doesn't contain the answer at all, say "
        "so rather than guessing.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {user_prompt}"
    )
