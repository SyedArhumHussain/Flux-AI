from pathlib import Path

import pytest

from voice_rag.config import Settings, get_settings
from voice_rag.rag.pipeline import RagPipeline
from voice_rag.rag.retriever import (
    NotImplementedRetriever,
    RagRetriever,
    build_retriever,
    get_retriever,
)


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


# -- NotImplementedRetriever (kept as an explicit placeholder) --


@pytest.mark.asyncio
async def test_not_implemented_retriever_raises():
    with pytest.raises(NotImplementedError):
        await NotImplementedRetriever().retrieve("anything", top_k=3)


# -- RagRetriever (adapter) --


@pytest.mark.asyncio
async def test_ragretriever_adapts_pipeline_results_to_state_chunk_shape(sample_doc_paths):
    pipeline = RagPipeline()
    pipeline.ingest(sample_doc_paths)
    retriever = RagRetriever(pipeline)

    results = await retriever.retrieve("What is the TTFA latency budget target?", top_k=3)
    assert len(results) == 3
    for chunk in results:
        assert set(chunk.keys()) == {"text", "source", "score"}
        assert chunk["source"]
        assert isinstance(chunk["score"], float)


@pytest.mark.asyncio
async def test_ragretriever_empty_pipeline_returns_no_chunks():
    retriever = RagRetriever(RagPipeline())
    assert await retriever.retrieve("anything", top_k=5) == []


@pytest.mark.asyncio
async def test_ragretriever_uses_reranked_retrieval(sample_doc_paths):
    """The adapter should call `retrieve_reranked`, not bare hybrid or
    dense — the best-evaluated method per ADR 0002/0003. Verified by
    spying on the pipeline method rather than re-asserting rerank's own
    behavior (already covered by test_reranker.py)."""
    pipeline = RagPipeline()
    pipeline.ingest(sample_doc_paths)
    calls = []
    original = pipeline.aretrieve_reranked

    async def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return await original(*args, **kwargs)

    pipeline.aretrieve_reranked = spy
    retriever = RagRetriever(pipeline)
    await retriever.retrieve("latency budget", top_k=4)
    assert len(calls) == 1
    assert calls[0][1]["top_k"] == 4


# -- build_retriever / get_retriever (settings -> retriever) --


def test_build_retriever_with_neither_configured_returns_empty_but_working_retriever():
    retriever = build_retriever(_settings())
    assert len(retriever.pipeline) == 0


@pytest.mark.asyncio
async def test_build_retriever_uses_rag_docs_dir_to_ingest_at_construction(fixtures_dir: Path):
    retriever = build_retriever(_settings(rag_docs_dir=str(fixtures_dir)))
    assert len(retriever.pipeline) > 0

    results = await retriever.retrieve(
        "What water temperature should I use to brew coffee?", top_k=1
    )
    assert len(results) == 1
    assert "coffee" in results[0]["source"]


@pytest.mark.asyncio
async def test_build_retriever_uses_rag_index_path_to_load_a_persisted_index(
    sample_doc_paths, tmp_path: Path
):
    writer = RagPipeline()
    writer.ingest(sample_doc_paths)
    store_path = tmp_path / "index.jsonl"
    writer.save(store_path)

    retriever = build_retriever(_settings(rag_index_path=str(store_path)))
    assert len(retriever.pipeline) == len(writer)

    results = await retriever.retrieve("latency budget retrieval", top_k=2)
    assert len(results) == 2


def test_build_retriever_index_path_takes_precedence_over_docs_dir(
    sample_doc_paths, fixtures_dir: Path, tmp_path: Path
):
    writer = RagPipeline()
    writer.ingest([sample_doc_paths[0]])  # a single-document index
    store_path = tmp_path / "index.jsonl"
    writer.save(store_path)

    retriever = build_retriever(
        _settings(rag_index_path=str(store_path), rag_docs_dir=str(fixtures_dir))
    )
    # Loaded the single-document index, not re-ingested the whole fixtures dir.
    assert len(retriever.pipeline) == len(writer)


def test_get_retriever_is_cached():
    try:
        assert get_retriever() is get_retriever()
    finally:
        get_settings.cache_clear()
        get_retriever.cache_clear()
