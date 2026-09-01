from pathlib import Path

import pytest

from voice_rag.rag.types import Chunk
from voice_rag.rag.vector_store import LocalVectorStore


def _chunk(chunk_id: str, source: str = "doc.md") -> Chunk:
    return Chunk(
        id=chunk_id,
        document_id="doc",
        source=source,
        text=f"text for {chunk_id}",
        chunk_index=0,
        token_count=3,
        char_start=0,
        char_end=10,
    )


def test_add_and_search_ranks_by_cosine_similarity():
    store = LocalVectorStore()
    store.add(
        [_chunk("a"), _chunk("b"), _chunk("c")],
        [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]],
    )
    results = store.search([1.0, 0.0], top_k=3)
    assert [chunk.id for chunk, _ in results] == ["a", "b", "c"]
    assert results[0][1] > results[1][1] > results[2][1]


def test_search_respects_top_k():
    store = LocalVectorStore()
    store.add(
        [_chunk("a"), _chunk("b"), _chunk("c")],
        [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]],
    )
    results = store.search([1.0, 0.0], top_k=1)
    assert len(results) == 1
    assert results[0][0].id == "a"


def test_search_respects_score_threshold():
    store = LocalVectorStore()
    store.add([_chunk("a"), _chunk("c")], [[1.0, 0.0], [0.0, 1.0]])
    results = store.search([1.0, 0.0], top_k=10, score_threshold=0.5)
    assert [chunk.id for chunk, _ in results] == ["a"]


def test_search_on_empty_store_returns_empty_list():
    store = LocalVectorStore()
    assert store.search([1.0, 0.0], top_k=5) == []


def test_add_rejects_mismatched_lengths():
    store = LocalVectorStore()
    with pytest.raises(ValueError):
        store.add([_chunk("a"), _chunk("b")], [[1.0, 0.0]])


def test_len_and_clear():
    store = LocalVectorStore()
    store.add([_chunk("a")], [[1.0, 0.0]])
    assert len(store) == 1
    store.clear()
    assert len(store) == 0


def test_save_and_load_round_trip(tmp_path: Path):
    store = LocalVectorStore()
    store.add(
        [_chunk("a", source="a.md"), _chunk("b", source="b.md")],
        [[1.0, 0.0], [0.0, 1.0]],
    )
    path = tmp_path / "store.jsonl"
    store.save(path)

    loaded = LocalVectorStore.load(path)
    assert len(loaded) == 2
    original_results = store.search([1.0, 0.0], top_k=2)
    loaded_results = loaded.search([1.0, 0.0], top_k=2)
    assert [c.id for c, _ in original_results] == [c.id for c, _ in loaded_results]
    assert [s for _, s in original_results] == pytest.approx([s for _, s in loaded_results])


def test_search_rejects_dimension_mismatch():
    store = LocalVectorStore()
    store.add([_chunk("a")], [[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        store.search([1.0, 0.0], top_k=1)


def test_search_metadata_filter_narrows_before_scoring():
    store = LocalVectorStore()
    store.add(
        [_chunk("a", source="a.md"), _chunk("b", source="b.md")],
        [[1.0, 0.0], [0.99, 0.01]],  # "b" would normally outrank "a" is false here, but is close
    )
    results = store.search([1.0, 0.0], top_k=10, metadata_filter={"source": "b.md"})
    assert [c.id for c, _ in results] == ["b"]


def test_search_metadata_filter_excludes_all_returns_empty():
    store = LocalVectorStore()
    store.add([_chunk("a")], [[1.0, 0.0]])
    assert store.search([1.0, 0.0], top_k=10, metadata_filter={"source": "nope.md"}) == []


def test_chunks_accessor_returns_all_embedded_chunks():
    store = LocalVectorStore()
    store.add(
        [_chunk("a", source="a.md"), _chunk("b", source="b.md")],
        [[1.0, 0.0], [0.0, 1.0]],
    )
    chunks = store.chunks()
    assert {c.id for c in chunks} == {"a", "b"}
    assert all(hasattr(c, "embedding") for c in chunks)
