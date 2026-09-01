import asyncio
import time

import pytest

from voice_rag.rag.config import RagConfig
from voice_rag.rag.dense_retriever import DenseRetriever
from voice_rag.rag.embeddings import LocalHashingEmbeddingProvider
from voice_rag.rag.hybrid_retriever import HybridRetriever, deduplicate, reciprocal_rank_fusion
from voice_rag.rag.sparse_retriever import BM25Index, SparseRetriever
from voice_rag.rag.types import RetrievedChunk
from voice_rag.rag.vector_store import LocalVectorStore


def _rc(
    chunk_id: str, source: str = "doc.md", score: float = 1.0, text: str = "text"
) -> RetrievedChunk:
    return RetrievedChunk(text=text, source=source, score=score, chunk_id=chunk_id)


# -- reciprocal_rank_fusion --


def test_rrf_chunk_only_in_dense_list_keeps_its_rank_contribution():
    dense = [_rc("a"), _rc("b"), _rc("c")]
    fused = reciprocal_rank_fusion({"dense": dense, "sparse": []}, k=60)
    assert [c.chunk_id for c in fused] == ["a", "b", "c"]
    assert fused[0].score == pytest.approx(1 / 61)
    assert fused[0].method == "dense"


def test_rrf_chunk_in_both_lists_scores_higher_than_either_alone():
    dense = [_rc("a"), _rc("b")]
    sparse = [_rc("b"), _rc("a")]
    fused = reciprocal_rank_fusion({"dense": dense, "sparse": sparse}, k=60)
    # both "a" and "b" appear in both lists (rank 1 in one, rank 2 in the
    # other) so they tie; either order is valid, but both must outscore a
    # hypothetical single-list appearance.
    assert {c.chunk_id for c in fused} == {"a", "b"}
    for c in fused:
        assert c.score == pytest.approx(1 / 61 + 1 / 62)
        assert c.method == "hybrid"
        assert set(c.metadata["retrieval_methods"]) == {"dense", "sparse"}


def test_rrf_chunk_appearing_in_both_outranks_single_list_chunk():
    dense = [_rc("only_dense"), _rc("shared")]
    sparse = [_rc("shared"), _rc("only_sparse")]
    fused = reciprocal_rank_fusion({"dense": dense, "sparse": sparse}, k=60)
    order = [c.chunk_id for c in fused]
    assert order[0] == "shared"


def test_rrf_empty_lists_returns_empty():
    assert reciprocal_rank_fusion({"dense": [], "sparse": []}) == []


def test_rrf_is_deterministic_given_ties():
    dense = [_rc("a"), _rc("b")]
    sparse: list[RetrievedChunk] = []
    first = reciprocal_rank_fusion({"dense": dense, "sparse": sparse})
    second = reciprocal_rank_fusion({"dense": dense, "sparse": sparse})
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]


# -- deduplicate --


def test_deduplicate_drops_near_identical_text():
    a = _rc("a", text="the retrieval latency budget stays inside the pipeline target")
    b = _rc("b", text="the retrieval latency budget stays inside the pipeline target zone")
    results = deduplicate([a, b], similarity_threshold=0.8)
    assert len(results) == 1
    assert results[0].chunk_id == "a"  # higher-ranked (first) one is kept


def test_deduplicate_keeps_genuinely_different_chunks():
    a = _rc("a", text="the retrieval latency budget stays inside the pipeline")
    b = _rc("b", text="brew coffee with fresh water and whole beans")
    results = deduplicate([a, b], similarity_threshold=0.9)
    assert {r.chunk_id for r in results} == {"a", "b"}


def test_deduplicate_empty_text_chunks_are_not_treated_as_duplicates_of_each_other():
    a = _rc("a", text="")
    b = _rc("b", text="")
    results = deduplicate([a, b], similarity_threshold=0.9)
    assert len(results) == 2


# -- HybridRetriever --


@pytest.fixture
def hybrid(sample_doc_paths) -> HybridRetriever:
    config = RagConfig(top_k=8)
    embedder = LocalHashingEmbeddingProvider(dimension=config.embedding_dimension)
    store = LocalVectorStore()
    sparse_index = BM25Index()

    from voice_rag.rag.chunking import chunk_document
    from voice_rag.rag.parsing import parse_documents

    documents, skipped = parse_documents(sample_doc_paths)
    assert skipped == []
    chunks = [
        c
        for doc in documents
        for c in chunk_document(
            doc,
            strategy=config.chunking_strategy,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
    ]
    store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    sparse_index.add(chunks)

    dense = DenseRetriever(store, embedder, config)
    sparse = SparseRetriever(sparse_index, config)
    return HybridRetriever(dense, sparse, config)


def test_hybrid_retrieve_every_result_has_a_source(hybrid: HybridRetriever):
    for r in hybrid.retrieve("How does LiveKit handle barge-in?", top_k=5):
        assert r.source
        assert r.method in {"dense", "sparse", "hybrid"}


def test_hybrid_retrieve_relevant_doc_ranks_above_irrelevant(hybrid: HybridRetriever):
    results = hybrid.retrieve("What water temperature should I use to brew coffee?", top_k=3)
    assert results
    assert "coffee" in results[0].source


def test_hybrid_retrieve_respects_top_k(hybrid: HybridRetriever):
    assert len(hybrid.retrieve("latency budget retrieval", top_k=2)) == 2


def test_hybrid_retrieve_empty_query_returns_no_results(hybrid: HybridRetriever):
    assert hybrid.retrieve("   ") == []


def test_hybrid_metadata_filter_narrows_results(hybrid: HybridRetriever):
    results = hybrid.retrieve(
        "latency budget",
        top_k=8,
        metadata_filter={"source": str(next(iter(hybrid.dense.store.chunks())).source)},
    )
    sources = {r.source for r in results}
    assert len(sources) <= 1


@pytest.mark.asyncio
async def test_hybrid_aretrieve_matches_sync_retrieve_result_set(hybrid: HybridRetriever):
    sync_ids = {r.chunk_id for r in hybrid.retrieve("hybrid retrieval fusion", top_k=5)}
    async_ids = {r.chunk_id for r in await hybrid.aretrieve("hybrid retrieval fusion", top_k=5)}
    assert sync_ids == async_ids


@pytest.mark.asyncio
async def test_hybrid_aretrieve_runs_dense_and_sparse_concurrently(hybrid: HybridRetriever):
    """Both underlying retrievers should be in flight at the same time,
    not one-after-another — patch both with an artificial delay and check
    the wall-clock time is close to one delay, not the sum of two."""
    delay = 0.05
    original_dense = hybrid.dense.retrieve
    original_sparse = hybrid.sparse.retrieve

    def slow_dense(*args, **kwargs):
        time.sleep(delay)
        return original_dense(*args, **kwargs)

    def slow_sparse(*args, **kwargs):
        time.sleep(delay)
        return original_sparse(*args, **kwargs)

    hybrid.dense.retrieve = slow_dense
    hybrid.sparse.retrieve = slow_sparse
    try:
        start = asyncio.get_event_loop().time()
        await hybrid.aretrieve("latency budget", top_k=3)
        elapsed = asyncio.get_event_loop().time() - start
    finally:
        hybrid.dense.retrieve = original_dense
        hybrid.sparse.retrieve = original_sparse

    # Sequential would take >= 2*delay; concurrent should stay well under
    # that (generous margin for scheduling overhead in CI).
    assert elapsed < delay * 1.8
