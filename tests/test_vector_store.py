from rag_engine.vector_store import make_point_id


def test_make_point_id_deterministic():
    """Same source + same chunk text should always produce the same ID."""
    id1 = make_point_id("doc.pdf", "some chunk text")
    id2 = make_point_id("doc.pdf", "some chunk text")
    assert id1 == id2


def test_make_point_id_differs_by_source():
    """Same chunk text but different source files should NOT collide."""
    id1 = make_point_id("doc_a.pdf", "identical text")
    id2 = make_point_id("doc_b.pdf", "identical text")
    assert id1 != id2


def test_make_point_id_differs_by_content():
    """Same source but different chunk content should NOT collide."""
    id1 = make_point_id("doc.pdf", "chunk one")
    id2 = make_point_id("doc.pdf", "chunk two")
    assert id1 != id2


def test_make_point_id_is_string():
    result = make_point_id("doc.pdf", "chunk")
    assert isinstance(result, str)
    assert len(result) == 32
