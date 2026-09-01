from pathlib import Path

import pytest

from voice_rag.rag.config import RagConfig
from voice_rag.rag.pipeline import RagPipeline


def test_ingest_reports_documents_and_chunks(sample_doc_paths):
    pipeline = RagPipeline()
    report = pipeline.ingest(sample_doc_paths)
    assert report.documents_ingested == 4
    assert report.chunks_created > 0
    assert report.skipped == []
    assert report.duration_ms >= 0
    assert len(pipeline) == report.chunks_created


def test_ingest_skips_missing_files_without_raising(sample_doc_paths, tmp_path: Path):
    pipeline = RagPipeline()
    report = pipeline.ingest([*sample_doc_paths, tmp_path / "missing.md"])
    assert report.documents_ingested == 4
    assert str(tmp_path / "missing.md") in report.skipped


def test_retrieve_before_ingest_returns_empty(sample_doc_paths):
    pipeline = RagPipeline()
    assert pipeline.retrieve("anything") == []


def test_retrieve_after_ingest_returns_grounded_chunks(sample_doc_paths):
    pipeline = RagPipeline()
    pipeline.ingest(sample_doc_paths)
    results = pipeline.retrieve("What is the TTFA latency budget target?", top_k=5)
    assert len(results) == 5
    assert all(r.source for r in results)


def test_top_k_override_takes_precedence_over_config(sample_doc_paths):
    pipeline = RagPipeline(config=RagConfig(top_k=8))
    pipeline.ingest(sample_doc_paths)
    assert len(pipeline.retrieve("latency", top_k=2)) == 2
    assert len(pipeline.retrieve("latency")) == 8


@pytest.mark.asyncio
async def test_pipeline_aretrieve(sample_doc_paths):
    pipeline = RagPipeline()
    pipeline.ingest(sample_doc_paths)
    results = await pipeline.aretrieve("hybrid retrieval", top_k=3)
    assert len(results) == 3


def test_save_and_load_round_trip_preserves_retrieval(sample_doc_paths, tmp_path: Path):
    pipeline = RagPipeline()
    pipeline.ingest(sample_doc_paths)
    before = pipeline.retrieve("latency budget", top_k=3)

    store_path = tmp_path / "store.jsonl"
    pipeline.save(store_path)

    restored = RagPipeline.load(store_path, config=pipeline.config, embedder=pipeline.embedder)
    after = restored.retrieve("latency budget", top_k=3)

    assert [r.chunk_id for r in before] == [r.chunk_id for r in after]
    assert [r.score for r in before] == pytest.approx([r.score for r in after])


def test_ingest_is_idempotent_safe_to_call_twice(sample_doc_paths):
    pipeline = RagPipeline()
    pipeline.ingest(sample_doc_paths)
    count_after_first = len(pipeline)
    pipeline.ingest(sample_doc_paths)
    # Re-ingesting the same files overwrites chunks by (stable) id rather
    # than duplicating them.
    assert len(pipeline) == count_after_first


# -- Sparse (BM25) --


def test_ingest_also_populates_the_sparse_index(sample_doc_paths):
    pipeline = RagPipeline()
    report = pipeline.ingest(sample_doc_paths)
    assert len(pipeline.sparse_index) == report.chunks_created


def test_retrieve_sparse_returns_grounded_chunks(sample_doc_paths):
    pipeline = RagPipeline()
    pipeline.ingest(sample_doc_paths)
    # BM25 only returns chunks sharing at least one query term, so this
    # can legitimately be fewer than top_k=5 (unlike dense, which scores
    # every chunk) — assert it's grounded and bounded, not an exact count.
    results = pipeline.retrieve_sparse("What is the TTFA latency budget target?", top_k=5)
    assert 0 < len(results) <= 5
    assert all(r.source and r.method == "sparse" for r in results)


def test_ingest_sparse_index_is_idempotent_too(sample_doc_paths):
    pipeline = RagPipeline()
    pipeline.ingest(sample_doc_paths)
    count_after_first = len(pipeline.sparse_index)
    pipeline.ingest(sample_doc_paths)
    assert len(pipeline.sparse_index) == count_after_first


# -- Hybrid (RRF) --


def test_retrieve_hybrid_returns_grounded_chunks(sample_doc_paths):
    pipeline = RagPipeline()
    pipeline.ingest(sample_doc_paths)
    results = pipeline.retrieve_hybrid("What is the TTFA latency budget target?", top_k=5)
    assert len(results) == 5
    assert all(r.source for r in results)


@pytest.mark.asyncio
async def test_aretrieve_hybrid_uses_concurrent_gather(sample_doc_paths):
    pipeline = RagPipeline()
    pipeline.ingest(sample_doc_paths)
    results = await pipeline.aretrieve_hybrid("hybrid retrieval fusion", top_k=3)
    assert len(results) == 3


def test_dense_sparse_hybrid_all_agree_on_the_easy_case(sample_doc_paths):
    """A query with strong, unambiguous lexical + semantic overlap with
    exactly one document should top-rank that document across all three
    retrieval methods — a sanity check that hybrid isn't silently worse
    than either input on the easy cases."""
    pipeline = RagPipeline()
    pipeline.ingest(sample_doc_paths)
    query = "What water temperature should I use to brew coffee?"
    dense_top = pipeline.retrieve(query, top_k=1)[0].source
    sparse_top = pipeline.retrieve_sparse(query, top_k=1)[0].source
    hybrid_top = pipeline.retrieve_hybrid(query, top_k=1)[0].source
    assert "coffee" in dense_top
    assert "coffee" in sparse_top
    assert "coffee" in hybrid_top


# -- Reranked (hybrid + lexical second-stage rescoring) --


def test_retrieve_reranked_returns_grounded_chunks(sample_doc_paths):
    pipeline = RagPipeline()
    pipeline.ingest(sample_doc_paths)
    results = pipeline.retrieve_reranked("What is the TTFA latency budget target?", top_k=5)
    assert len(results) == 5
    assert all(r.source for r in results)


def test_retrieve_reranked_keyword_query_ranks_relevant_doc_first(sample_doc_paths):
    pipeline = RagPipeline()
    pipeline.ingest(sample_doc_paths)
    results = pipeline.retrieve_reranked("What is the retrieval budget in milliseconds?", top_k=3)
    assert results
    assert "latency_budgets" in results[0].source


@pytest.mark.asyncio
async def test_aretrieve_reranked_matches_sync_result_set(sample_doc_paths):
    pipeline = RagPipeline()
    pipeline.ingest(sample_doc_paths)
    sync_ids = {r.chunk_id for r in pipeline.retrieve_reranked("hybrid retrieval fusion", top_k=3)}
    async_ids = {
        r.chunk_id for r in await pipeline.aretrieve_reranked("hybrid retrieval fusion", top_k=3)
    }
    assert sync_ids == async_ids


# -- Persistence rebuilds the sparse index too --


def test_load_rebuilds_sparse_index_from_the_reloaded_store(sample_doc_paths, tmp_path: Path):
    pipeline = RagPipeline()
    pipeline.ingest(sample_doc_paths)
    sparse_before = pipeline.retrieve_sparse("latency budget", top_k=3)

    store_path = tmp_path / "store.jsonl"
    pipeline.save(store_path)

    restored = RagPipeline.load(store_path, config=pipeline.config, embedder=pipeline.embedder)
    assert len(restored.sparse_index) == len(pipeline.sparse_index)

    sparse_after = restored.retrieve_sparse("latency budget", top_k=3)
    assert [r.chunk_id for r in sparse_before] == [r.chunk_id for r in sparse_after]
