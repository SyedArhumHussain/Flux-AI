"""Data types for the standalone RAG pipeline.

Deliberately self-contained: nothing here imports `voice_rag.agents`,
`fastapi`, or `langgraph`. `RetrievedChunk` mirrors the shape of
`voice_rag.agents.state.RetrievedChunk` (`text`, `source`, `score`) on
purpose so a future Phase 2 integration can adapt one to the other with a
trivial field mapping — see `docs/adr/0001-standalone-rag-foundation.md`.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A single parsed source document, before chunking."""

    id: str
    source: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A chunk of a document, with enough metadata to cite it unambiguously."""

    id: str
    document_id: str
    source: str
    text: str
    chunk_index: int
    token_count: int
    char_start: int
    char_end: int
    heading_path: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EmbeddedChunk(Chunk):
    """A `Chunk` plus its embedding vector, as stored in the vector store."""

    embedding: list[float]


class RetrievedChunk(BaseModel):
    """A chunk returned by retrieval, with a relevance score and provenance.

    `source` is mandatory and never fabricated — chunks with no resolvable
    source are dropped rather than returned with a placeholder.
    """

    text: str
    source: str
    score: float
    chunk_id: str
    method: str = "dense"
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_state_chunk(self) -> dict[str, Any]:
        """Adapt to the shape of `voice_rag.agents.state.RetrievedChunk`.

        Convenience for the Phase 2 LangGraph integration seam
        (`voice_rag.rag.retriever.Retriever`) — this module does not import
        `voice_rag.agents` itself, so the caller constructs the TypedDict.
        """
        return {"text": self.text, "source": self.source, "score": self.score}


class IngestionReport(BaseModel):
    """Summary of a single `ingest()` call."""

    documents_ingested: int
    chunks_created: int
    embedding_dimension: int
    duration_ms: float
    skipped: list[str] = Field(default_factory=list)
