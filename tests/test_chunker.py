from rag_engine.chunker import chunk_text


def test_chunk_text_basic():
    text = " ".join([f"word{i}" for i in range(100)])
    chunks = chunk_text(text, chunk_size=50, overlap=10)
    assert len(chunks) > 1
    assert all(isinstance(c, str) for c in chunks)


def test_chunk_text_no_empty_chunks():
    text = "hello world"
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    assert all(c.strip() != "" for c in chunks)


def test_chunk_text_overlap_creates_shared_words():
    text = " ".join([f"word{i}" for i in range(20)])
    chunks = chunk_text(text, chunk_size=10, overlap=5)
    # With overlap, consecutive chunks should share some words
    first_words = set(chunks[0].split())
    second_words = set(chunks[1].split())
    assert len(first_words & second_words) > 0


def test_chunk_text_empty_input():
    chunks = chunk_text("", chunk_size=500, overlap=50)
    assert chunks == []
