from pathlib import Path

from voice_rag.rag.chunking import (
    ChunkingStrategy,
    FixedSizeChunker,
    StructuralChunker,
    chunk_document,
)
from voice_rag.rag.parsing import parse_document
from voice_rag.rag.types import Document


def _long_document(word_count: int = 1000) -> Document:
    text = " ".join(f"word{i}" for i in range(word_count))
    return Document(id="doc-1", source="synthetic.txt", text=text)


def test_fixed_size_chunker_respects_chunk_size():
    doc = _long_document(1000)
    chunker = FixedSizeChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.chunk(doc)
    assert len(chunks) > 1
    for chunk in chunks[:-1]:
        assert chunk.token_count == 100


def test_fixed_size_chunker_overlap_shares_tokens():
    doc = _long_document(1000)
    chunker = FixedSizeChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.chunk(doc)
    first_words = set(chunks[0].text.split())
    second_words = set(chunks[1].text.split())
    assert first_words & second_words  # overlap region shares tokens


def test_fixed_size_chunker_char_offsets_map_back_to_source():
    doc = _long_document(50)
    chunker = FixedSizeChunker(chunk_size=10, chunk_overlap=2)
    for chunk in chunker.chunk(doc):
        assert doc.text[chunk.char_start : chunk.char_end] == chunk.text


def test_fixed_size_chunker_rejects_invalid_overlap():
    import pytest

    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=0, chunk_overlap=0)


def test_fixed_size_chunker_empty_document_returns_no_chunks():
    doc = Document(id="empty", source="empty.txt", text="   \n  ")
    chunks = FixedSizeChunker(chunk_size=100, chunk_overlap=10).chunk(doc)
    assert chunks == []


def test_structural_chunker_tracks_heading_path(fixtures_dir: Path):
    doc = parse_document(fixtures_dir / "latency_budgets.md")
    chunks = StructuralChunker(chunk_size=400, chunk_overlap=50).chunk(doc)

    by_heading = {tuple(c.heading_path): c for c in chunks}
    assert ("Latency Budgets", "Critical Path Stages") in by_heading
    critical_path_chunk = by_heading[("Latency Budgets", "Critical Path Stages")]
    assert "STT finalization" in critical_path_chunk.text
    # The heading line itself is metadata, not duplicated into the body.
    assert "## Critical Path Stages" not in critical_path_chunk.text


def test_structural_chunker_falls_back_when_no_headings():
    doc = _long_document(500)
    chunks = StructuralChunker(chunk_size=100, chunk_overlap=10).chunk(doc)
    assert len(chunks) > 1
    assert all(c.heading_path == [] for c in chunks)


def test_structural_chunker_splits_oversized_section():
    text = "# Big Section\n\n" + " ".join(f"tok{i}" for i in range(500))
    doc = Document(id="doc-2", source="big.md", text=text)
    chunks = StructuralChunker(chunk_size=100, chunk_overlap=10).chunk(doc)
    assert len(chunks) > 1
    assert all(c.heading_path == ["Big Section"] for c in chunks)


def test_chunk_document_dispatches_on_strategy(fixtures_dir: Path):
    doc = parse_document(fixtures_dir / "latency_budgets.md")
    structural = chunk_document(doc, ChunkingStrategy.STRUCTURAL, chunk_size=400, chunk_overlap=50)
    fixed = chunk_document(doc, ChunkingStrategy.FIXED, chunk_size=400, chunk_overlap=50)
    assert any(c.heading_path for c in structural)
    assert all(c.heading_path == [] for c in fixed)


def test_chunk_ids_are_unique_within_document(fixtures_dir: Path):
    doc = parse_document(fixtures_dir / "hybrid_rag.md")
    chunks = chunk_document(doc, ChunkingStrategy.STRUCTURAL, chunk_size=400, chunk_overlap=50)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.document_id == doc.id for c in chunks)
