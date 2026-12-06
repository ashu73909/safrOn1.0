from app.ingestion.chunker import chunk_text


def test_chunk_single_page_no_overlap_needed():
    pages = [(None, "one two three four five")]
    chunks = chunk_text(pages, chunk_size_words=10, overlap_words=2)
    assert len(chunks) == 1
    assert chunks[0]["text"] == "one two three four five"
    assert chunks[0]["page"] is None


def test_chunk_with_overlap_across_multiple_windows():
    words = [str(i) for i in range(1, 21)]  # "1" .. "20"
    pages = [(None, " ".join(words))]
    chunks = chunk_text(pages, chunk_size_words=10, overlap_words=3)

    # Windows should be: [0:10], [7:17], [14:20]
    assert chunks[0]["text"] == " ".join(words[0:10])
    assert chunks[1]["text"] == " ".join(words[7:17])
    assert chunks[2]["text"] == " ".join(words[14:20])


def test_chunk_preserves_page_numbers():
    pages = [(1, "alpha beta gamma"), (2, "delta epsilon zeta")]
    chunks = chunk_text(pages, chunk_size_words=10, overlap_words=2)
    assert [c["page"] for c in chunks] == [1, 2]


def test_chunk_skips_empty_pages():
    pages = [(1, ""), (2, "some real content here")]
    chunks = chunk_text(pages, chunk_size_words=10, overlap_words=2)
    assert len(chunks) == 1
    assert chunks[0]["page"] == 2


def test_overlap_must_be_smaller_than_chunk_size():
    import pytest

    with pytest.raises(ValueError):
        chunk_text([(None, "a b c")], chunk_size_words=5, overlap_words=5)
