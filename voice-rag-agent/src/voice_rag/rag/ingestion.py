"""Document ingestion pipeline for the RAG knowledge base.

Phase 1 (RAG Foundation): parses, chunks, embeds, and indexes documents
into a local dense vector store via `RagPipeline`, independent of
LiveKit/FastAPI/LangGraph. Sparse (BM25) indexing and dense+sparse fusion
are deferred to Phase 2 — see
`docs/adr/0001-standalone-rag-foundation.md` and
`docs/development/rag_development.md`.
"""

from __future__ import annotations

from pathlib import Path

from voice_rag.rag.pipeline import RagPipeline
from voice_rag.rag.types import IngestionReport


def ingest_documents(
    paths: list[str | Path],
    pipeline: RagPipeline | None = None,
) -> IngestionReport:
    """Chunk, embed, and index `paths` into a `RagPipeline`'s vector store.

    Pass an existing `pipeline` to ingest into (and later query) a shared
    store; otherwise a fresh one is created with default `RagConfig`
    (dense-only, local hashing embeddings) and discarded after this call —
    callers that need to retrieve afterward should build their own
    `RagPipeline` and pass it in.
    """
    if pipeline is None:
        pipeline = RagPipeline()
    return pipeline.ingest(paths)
