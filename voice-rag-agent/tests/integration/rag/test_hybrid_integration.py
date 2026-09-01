"""Integration coverage for Phase 2 (Hybrid RAG): dense-only vs
sparse-only vs hybrid RRF, end to end over the fixture corpus, plus a
retrieval-latency measurement for the concurrent hybrid path.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from voice_rag.config import get_settings
from voice_rag.rag.chunking import ChunkingStrategy
from voice_rag.rag.config import RagConfig
from voice_rag.rag.hybrid_retriever import deduplicate
from voice_rag.rag.pipeline import RagPipeline
from voice_rag.utils.latency import LatencyTracker, Stage

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "rag"
SAMPLE_DOC_PATHS = [
    FIXTURES_DIR / "latency_budgets.md",
    FIXTURES_DIR / "hybrid_rag.md",
    FIXTURES_DIR / "livekit_transport.md",
    FIXTURES_DIR / "coffee.txt",
]


@pytest.fixture
def pipeline() -> RagPipeline:
    p = RagPipeline()
    p.ingest(SAMPLE_DOC_PATHS)
    return p


def test_dense_retrieval_still_works_unchanged(pipeline: RagPipeline):
    """Ensures Phase 1's dense path is intact after wiring in sparse+hybrid."""
    results = pipeline.retrieve("What is the TTFA latency budget target?", top_k=3)
    assert len(results) == 3
    assert all(r.method == "dense" for r in results)


def test_sparse_retrieval_works_end_to_end(pipeline: RagPipeline):
    results = pipeline.retrieve_sparse("BM25 sparse retrieval keyword matching", top_k=3)
    assert results
    assert all(r.method == "sparse" for r in results)


def test_hybrid_fuses_dense_and_sparse(pipeline: RagPipeline):
    query = "Why fuse dense and sparse retrieval scores?"
    dense = pipeline.retrieve(query, top_k=5)
    sparse = pipeline.retrieve_sparse(query, top_k=5)
    hybrid = pipeline.retrieve_hybrid(query, top_k=5)

    assert hybrid
    dense_ids = {r.chunk_id for r in dense}
    sparse_ids = {r.chunk_id for r in sparse}
    hybrid_ids = {r.chunk_id for r in hybrid}
    # Hybrid's candidate pool is a superset drawn from both methods (before
    # final top_k truncation) — every hybrid result must trace back to at
    # least one of the two underlying methods, never fabricated.
    assert hybrid_ids <= (dense_ids | sparse_ids | _wider_pool_ids(pipeline, query))


def _wider_pool_ids(pipeline: RagPipeline, query: str) -> set[str]:
    # HybridRetriever asks each method for a *wider* candidate pool than
    # the final top_k=5 it was tested with above (see
    # RagConfig.hybrid_candidate_multiplier/hybrid_min_candidate_k) — so
    # re-derive that same pool size here to make the "never fabricated"
    # check exact rather than approximate.
    config = pipeline.config
    candidate_k = max(5 * config.hybrid_candidate_multiplier, config.hybrid_min_candidate_k)
    dense = pipeline.retrieve(query, top_k=candidate_k)
    sparse = pipeline.retrieve_sparse(query, top_k=candidate_k)
    return {r.chunk_id for r in dense} | {r.chunk_id for r in sparse}


def test_hybrid_result_every_chunk_traces_to_a_real_source(pipeline: RagPipeline):
    for r in pipeline.retrieve_hybrid("How does LiveKit handle barge-in?", top_k=5):
        assert r.source
        assert r.source.startswith(str(FIXTURES_DIR))


def test_metadata_filter_is_honored_across_all_three_methods(pipeline: RagPipeline):
    coffee_source = str(FIXTURES_DIR / "coffee.txt")
    query = "latency budget retrieval"  # a query coffee.txt has no real relevance to

    dense = pipeline.retrieve(query, top_k=8, metadata_filter={"source": coffee_source})
    sparse = pipeline.retrieve_sparse(query, top_k=8, metadata_filter={"source": coffee_source})
    hybrid = pipeline.retrieve_hybrid(query, top_k=8, metadata_filter={"source": coffee_source})

    for results in (dense, sparse, hybrid):
        assert all(r.source == coffee_source for r in results)


def test_hybrid_deduplicates_near_identical_overlap_chunks(tmp_path: Path):
    """FixedSizeChunker's overlap windows can produce near-duplicate
    adjacent chunks; hybrid should not return near-duplicates of the same
    passage twice within top_k."""
    long_text = " ".join(f"latency budget retrieval word{i}" for i in range(300))
    doc_path = tmp_path / "long.txt"
    doc_path.write_text(long_text)

    tmp_pipeline = RagPipeline(
        config=RagConfig(
            chunking_strategy=ChunkingStrategy.FIXED,
            chunk_size=50,
            chunk_overlap=45,  # heavy overlap -> near-duplicate adjacent chunks
        )
    )
    tmp_pipeline.ingest([doc_path])

    results = tmp_pipeline.retrieve_hybrid("latency budget retrieval", top_k=10)
    # No two returned chunks should be near-identical to each other —
    # deduplicating the already-deduplicated result is a no-op.
    assert deduplicate(results, similarity_threshold=0.92) == results


def test_retrieval_latency_all_three_methods_measured_against_budget():
    """Baseline latency for dense, sparse, and hybrid (concurrent) — see
    `docs/adr/0002-hybrid-rrf-retrieval.md` for the full before/after
    comparison. This asserts a real, tracked number exists, not that any
    method is faster than another."""
    pipeline = RagPipeline()
    pipeline.ingest(SAMPLE_DOC_PATHS)

    settings = get_settings()
    tracker = LatencyTracker(budgets=settings.latency_budgets)
    query = "What is the TTFA budget?"

    with tracker.measure(Stage.RETRIEVAL):
        dense_results = pipeline.retrieve(query, top_k=5)
    with tracker.measure(Stage.RETRIEVAL):
        sparse_results = pipeline.retrieve_sparse(query, top_k=5)
    with tracker.measure(Stage.RETRIEVAL):
        hybrid_results = pipeline.retrieve_hybrid(query, top_k=5)

    assert dense_results
    assert sparse_results
    assert hybrid_results
    assert len(tracker.results()) == 3
    assert all(r.duration_ms >= 0 for r in tracker.results())


@pytest.mark.asyncio
async def test_hybrid_async_concurrent_path_matches_sync_result_set():
    pipeline = RagPipeline()
    pipeline.ingest(SAMPLE_DOC_PATHS)
    query = "How does LiveKit handle a caller interrupting the agent?"

    sync_ids = {r.chunk_id for r in pipeline.retrieve_hybrid(query, top_k=5)}
    async_ids = {r.chunk_id for r in await pipeline.aretrieve_hybrid(query, top_k=5)}
    assert sync_ids == async_ids
