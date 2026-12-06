from app.retrieval.context_builder import (
    RAG_GROUNDING_INSTRUCTION,
    build_augmented_prompt,
    build_context_block,
)


def _chunk(filename="doc.pdf", page=3, text="some retrieved text"):
    return {
        "chunk_id": "c1",
        "doc_id": "d1",
        "filename": filename,
        "page": page,
        "text": text,
        "score": 1.0,
    }


def test_build_context_block_empty_list_returns_empty_string():
    assert build_context_block([]) == ""


def test_build_context_block_includes_filename_and_page():
    block = build_context_block([_chunk(filename="report.pdf", page=5, text="the content")])
    assert "report.pdf, p.5" in block
    assert "the content" in block


def test_build_context_block_omits_page_when_none():
    block = build_context_block([_chunk(filename="notes.md", page=None, text="notes body")])
    assert "notes.md, p." not in block
    assert "notes.md" in block


def test_build_context_block_numbers_multiple_chunks():
    block = build_context_block([_chunk(text="first"), _chunk(text="second")])
    assert "[1]" in block
    assert "[2]" in block


def test_build_augmented_prompt_returns_bare_prompt_when_no_context():
    result = build_augmented_prompt("what is the capital of France?", "")
    assert result == "what is the capital of France?"


def test_build_augmented_prompt_wraps_question_with_context():
    result = build_augmented_prompt("what does it say?", "[1] (doc.pdf)\nsome content")
    assert "some content" in result
    assert "what does it say?" in result
    assert "Context:" in result


def test_rag_grounding_instruction_addresses_false_denial():
    """
    Regression coverage for the observed failure mode: model claims 'no
    document access' even when context was actually retrieved. The
    instruction must explicitly counter that.
    """
    assert "access" in RAG_GROUNDING_INSTRUCTION.lower()
    assert "uploaded" in RAG_GROUNDING_INSTRUCTION.lower()
