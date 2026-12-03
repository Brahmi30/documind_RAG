import pytest

from backend.src.chunking import chunk_pages, split_text


def test_chunks_respect_max_size():
    text = "word " * 1000
    for c in split_text(text, chunk_size=200, overlap=40):
        assert len(c) <= 200


def test_overlap_shares_text_between_neighbours():
    text = " ".join(f"w{i}" for i in range(400))
    chunks = split_text(text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    tail_words = set(chunks[0].split()[-3:])
    assert tail_words & set(chunks[1].split())


def test_no_empty_chunks_and_short_text_is_single_chunk():
    assert split_text("   ", 100, 10) == []
    assert split_text("short text", 100, 10) == ["short text"]


def test_no_text_is_lost():
    text = " ".join(f"w{i}" for i in range(300))
    joined = " ".join(split_text(text, 150, 30))
    for i in range(300):
        assert f"w{i}" in joined.split()


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=10, overlap=10)


def test_page_metadata_and_ids():
    chunks = chunk_pages([(1, "alpha " * 100), (2, "beta " * 100)], source="a.pdf", chunk_size=200, overlap=30)
    assert {c["page"] for c in chunks} == {1, 2}
    assert len({c["id"] for c in chunks}) == len(chunks)
    assert all(c["source"] == "a.pdf" for c in chunks)
