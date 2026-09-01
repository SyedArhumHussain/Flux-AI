"""Basic dense retrieval over a `LocalVectorStore`.

This is the Phase 1 "RAG Foundation" retrieval engine: dense/embedding
search only. Hybrid (dense + sparse/BM25 fusion) is explicitly deferred —
see `docs/adr/0001-standalone-rag-foundation.md` — and will live behind
`voice_rag.rag.retriever.Retriever`, the existing LangGraph-facing
Protocol, in Phase 2.
"""

from __future__ import annotations

import asyncio

from voice_rag.rag.config import RagConfig
from voice_rag.rag.embeddings import EmbeddingProvider
from voice_rag.rag.filtering import MetadataFilter
from voice_rag.rag.types import RetrievedChunk
from voice_rag.rag.vector_store import LocalVectorStore


class DenseRetriever:
    """Embeds a query and returns the top-k nearest chunks by cosine score."""

    def __init__(
        self,
        store: LocalVectorStore,
        embedder: EmbeddingProvider,
        config: RagConfig | None = None,
    ):
        self.store = store
        self.embedder = embedder
        self.config = config if config is not None else RagConfig()

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Return the top-k most relevant chunks for `query`.

        Never fabricates a source: every returned chunk carries the
        `source` of the document it came from.
        """
        if not query.strip():
            return []

        resolved_top_k = top_k if top_k is not None else self.config.top_k
        resolved_threshold = (
            score_threshold if score_threshold is not None else self.config.score_threshold
        )

        query_embedding = self.embedder.embed_query(query)
        results = self.store.search(
            query_embedding,
            top_k=resolved_top_k,
            score_threshold=resolved_threshold,
            metadata_filter=metadata_filter,
        )
        return [
            RetrievedChunk(
                text=chunk.text,
                source=chunk.source,
                score=score,
                chunk_id=chunk.id,
                method="dense",
                metadata={"heading_path": chunk.heading_path, **chunk.metadata},
            )
            for chunk, score in results
        ]

    async def aretrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Async wrapper around `retrieve`, off the event loop thread.

        The local store is CPU-bound, not I/O-bound, so this doesn't buy
        concurrency today — it exists so the eventual LangGraph
        `retrieve_node` (which must be async per `CLAUDE.md` rule 1) can
        call this retriever without a rewrite when Phase 2 wires it in,
        and so `HybridRetriever.aretrieve` can fan this out alongside
        `SparseRetriever.aretrieve` via `asyncio.gather`.
        """
        return await asyncio.to_thread(
            self.retrieve, query, top_k, score_threshold, metadata_filter
        )
