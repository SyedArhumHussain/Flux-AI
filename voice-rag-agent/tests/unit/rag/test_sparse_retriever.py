import pytest

from voice_rag.rag.config import RagConfig
from voice_rag.rag.sparse_retriever import BM25Index, SparseRetriever
from voice_rag.rag.types import Chunk


def _chunk(chunk_id: str, text: str, source: str = "doc.md", **meta) -> Chunk:
    return Chunk(
        id=chunk_id,
        document_id="doc",
        source=source,
        text=text,
        chunk_index=0,
        token_count=len(text.split()),
        char_start=0,
        char_end=len(text),
        metadata=meta,
    )


CORPUS = [
    _chunk("a", "The retrieval latency budget stays inside the RAG pipeline target."),
    _chunk("b", "LiveKit handles barge-in when the caller interrupts the agent."),
    _chunk("c", "Brew coffee with fresh water and whole beans for the best flavor."),
]


@pytest.fixture
def index() -> BM25Index:
    idx = BM25Index()
    idx.add(CORPUS)
    return idx


def test_search_ranks_exact_term_match_top(index: BM25Index):
    results = index.search("retrieval latency budget", top_k=3)
    assert results[0][0].id == "a"
    assert results[0][1] > 0


def test_search_excludes_chunks_with_no_term_overlap(index: BM25Index):
    results = index.search("coffee beans", top_k=3)
    ids = [c.id for c, _ in results]
    assert "c" in ids
    assert "a" not in ids and "b" not in ids


def test_search_empty_query_returns_no_results(index: BM25Index):
    assert index.search("   ", top_k=3) == []


def test_search_on_empty_index_returns_no_results():
    assert BM25Index().search("anything", top_k=3) == []


def test_add_overwrites_by_chunk_id_not_duplicates():
    idx = BM25Index()
    idx.add([_chunk("x", "original text about latency")])
    assert len(idx) == 1
    idx.add([_chunk("x", "replaced text about coffee")])
    assert len(idx) == 1
    results = idx.search("coffee", top_k=1)
    assert results[0][0].text == "replaced text about coffee"
    assert idx.search("latency", top_k=1) == []


def test_search_respects_top_k():
    idx = BM25Index()
    idx.add(
        [
            _chunk("a", "retrieval latency budget for the pipeline"),
            _chunk("b", "retrieval latency budget for the agent"),
            _chunk("c", "retrieval latency budget for the caller"),
        ]
    )
    results = idx.search("retrieval latency budget", top_k=1)
    assert len(results) == 1


def test_search_metadata_filter():
    idx = BM25Index()
    idx.add(
        [
            _chunk("a", "retrieval latency budget", source="x.md", format="md"),
            _chunk("b", "retrieval latency budget", source="y.pdf", format="pdf"),
        ]
    )
    results = idx.search("retrieval latency", top_k=5, metadata_filter={"format": "pdf"})
    assert [c.id for c, _ in results] == ["b"]


def test_clear_empties_index():
    idx = BM25Index()
    idx.add(CORPUS)
    idx.clear()
    assert len(idx) == 0
    assert idx.search("retrieval", top_k=3) == []


# -- SparseRetriever wrapper --


@pytest.fixture
def retriever(index: BM25Index) -> SparseRetriever:
    return SparseRetriever(index, RagConfig(top_k=8))


def test_retrieve_returns_retrieved_chunks_with_method_sparse(retriever: SparseRetriever):
    # Only 1 of the 3 CORPUS chunks shares any term with this query — BM25
    # correctly returns fewer than top_k rather than padding with
    # zero-overlap chunks (unlike dense cosine, which scores every chunk).
    results = retriever.retrieve("retrieval latency budget", top_k=2)
    assert len(results) == 1
    assert all(r.method == "sparse" for r in results)
    assert all(r.source for r in results)


def test_retrieve_returns_up_to_top_k_when_enough_chunks_match():
    idx = BM25Index()
    idx.add(
        [
            _chunk("a", "retrieval latency budget for the pipeline"),
            _chunk("b", "retrieval latency budget for the agent"),
            _chunk("c", "retrieval latency budget for the caller"),
        ]
    )
    retriever = SparseRetriever(idx, RagConfig(top_k=8))
    results = retriever.retrieve("retrieval latency budget", top_k=2)
    assert len(results) == 2


def test_retrieve_empty_query_returns_no_results(retriever: SparseRetriever):
    assert retriever.retrieve("") == []


@pytest.mark.asyncio
async def test_aretrieve_matches_sync_retrieve(retriever: SparseRetriever):
    sync_results = retriever.retrieve("coffee beans", top_k=2)
    async_results = await retriever.aretrieve("coffee beans", top_k=2)
    assert [r.chunk_id for r in sync_results] == [r.chunk_id for r in async_results]
