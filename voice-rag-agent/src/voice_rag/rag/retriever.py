"""Hybrid RAG retriever interface — and the graph-integration seam.

The `Retriever` Protocol below is what `agents/graph.py` depends on. Unlike
the rest of `voice_rag.rag` (deliberately independent of `agents`/LangGraph
— see `rag/__init__.py`), *this* module is expected to import both
`voice_rag.rag.pipeline` and `voice_rag.agents.state`/`voice_rag.config`:
it's the reserved bridge between the standalone RAG pipeline
(`docs/adr/0001-standalone-rag-foundation.md`) and the graph, sketched in
ADR 0001/0002/0003 and built here.

`RagRetriever` adapts `RagPipeline.aretrieve_reranked()` — dense + sparse
RRF fusion (`docs/adr/0002-hybrid-rrf-retrieval.md`) then a lexical
second-stage rescore (`docs/adr/0003-lexical-reranking.md`), the
best-evaluated retrieval method across both ADRs — to the `Retriever`
Protocol, via `RetrievedChunk.to_state_chunk()` (`rag/types.py`).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Protocol

from voice_rag.agents.state import RetrievedChunk
from voice_rag.config import Settings, get_settings
from voice_rag.rag.config import RagConfig
from voice_rag.rag.pipeline import RagPipeline
from voice_rag.utils.logging import get_logger

logger = get_logger(__name__)


class Retriever(Protocol):
    """Contract every retrieval backend (dense, sparse, hybrid) must satisfy."""

    async def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Return the top_k most relevant chunks for `query`, each with a
        `source` and a relevance `score`. Must never fabricate a source.
        """
        ...


class NotImplementedRetriever:
    """Placeholder retriever, kept for tests/manual construction that want
    to exercise the "retrieval unavailable" path explicitly. `graph.py`
    no longer uses this by default — see `RagRetriever`/`get_retriever`
    below — but raising here (rather than silently returning `[]`) is
    still useful wherever a caller specifically wants retrieval to be
    "unimplemented," not just "returned nothing this turn."
    """

    async def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        raise NotImplementedError(
            "This retriever is a deliberate placeholder. "
            "See rag/retriever.py:RagRetriever for the real implementation."
        )


class RagRetriever:
    """Adapts a `RagPipeline` to the `Retriever` Protocol via
    `retrieve_reranked()`/`aretrieve_reranked()` — dense + sparse RRF
    fusion, then lexical reranking (ADR 0002/0003).

    A thin adapter, not a reimplementation: all retrieval logic lives in
    `RagPipeline`/`HybridRetriever`/`RerankingRetriever`; this class only
    bridges `rag.types.RetrievedChunk` (pydantic) to
    `agents.state.RetrievedChunk` (the flat `TypedDict` `AgentState`
    needs) via `.to_state_chunk()`.
    """

    def __init__(self, pipeline: RagPipeline):
        self.pipeline = pipeline

    async def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        results = await self.pipeline.aretrieve_reranked(query, top_k=top_k)
        return [result.to_state_chunk() for result in results]  # type: ignore[misc]


def build_retriever(settings: Settings) -> RagRetriever:
    """Construct a `RagRetriever` from `settings`.

    Any index load/ingest I/O happens here — at construction time, not
    inside `retrieve_node` — per CLAUDE.md rule 1 ("No blocking I/O on
    the hot path"). `graph.py` calls the cached `get_retriever()` below
    (built once per process, mirroring `get_settings()`'s own caching);
    this plain, uncached constructor exists so tests can build a fresh
    retriever from arbitrary `Settings` without touching that cache.

    At most one of `settings.rag_index_path` / `settings.rag_docs_dir`
    should be set; `rag_index_path` takes precedence if both are (loading
    a persisted store is unambiguous, whereas ingesting on top of a
    loaded store would silently duplicate work). Neither set is a valid,
    expected foundation-phase state — retrieval is simply unconfigured,
    and the returned retriever's `.retrieve()` will return `[]` rather
    than raise (see `data/README.md`).
    """
    config = RagConfig(top_k=settings.rag_top_k)

    if settings.rag_index_path:
        pipeline = RagPipeline.load(settings.rag_index_path, config=config)
        logger.info("rag retriever: loaded persisted index from %s", settings.rag_index_path)
        return RagRetriever(pipeline)

    pipeline = RagPipeline(config=config)
    if settings.rag_docs_dir:
        doc_paths = sorted(Path(settings.rag_docs_dir).glob("*"))
        report = pipeline.ingest(doc_paths)
        logger.info(
            "rag retriever: ingested %s -> %d documents, %d chunks",
            settings.rag_docs_dir,
            report.documents_ingested,
            report.chunks_created,
        )
    else:
        logger.warning(
            "rag retriever: neither RAG_INDEX_PATH nor RAG_DOCS_DIR is set — "
            "retrieve_node will return no chunks until one is configured "
            "(see data/README.md)"
        )
    return RagRetriever(pipeline)


@lru_cache
def get_retriever() -> RagRetriever:
    """Process-wide cached retriever, built once from `get_settings()` —
    the same `@lru_cache` pattern `get_settings()` itself uses. Ensures
    index loading/ingestion never happens inside `retrieve_node` on the
    hot path; call `get_retriever.cache_clear()` (as tests do) to force a
    rebuild against changed settings."""
    return build_retriever(get_settings())
