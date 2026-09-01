"""`RagPipeline`: the single entry point tying ingestion and retrieval
together for standalone use and testing.

    pipeline = RagPipeline()
    pipeline.ingest(["docs/a.md", "docs/b.txt"])
    pipeline.retrieve("how does X work?")          # dense only (unchanged)
    pipeline.retrieve_sparse("how does X work?")   # BM25 only
    pipeline.retrieve_hybrid("how does X work?")   # dense + sparse, RRF-fused

Independent of LiveKit, FastAPI, and LangGraph by construction — every
module it imports (`config`, `parsing`, `chunking`, `embeddings`,
`vector_store`, `dense_retriever`, `sparse_retriever`, `hybrid_retriever`,
`types`) lives under `voice_rag.rag` and depends on nothing outside it
plus the stdlib/pydantic. See `docs/adr/0002-hybrid-rrf-retrieval.md`.
"""

from __future__ import annotations

import time
from pathlib import Path

from voice_rag.rag.chunking import chunk_document
from voice_rag.rag.config import RagConfig
from voice_rag.rag.dense_retriever import DenseRetriever
from voice_rag.rag.embeddings import EmbeddingProvider
from voice_rag.rag.filtering import MetadataFilter
from voice_rag.rag.hybrid_retriever import HybridRetriever
from voice_rag.rag.parsing import parse_documents
from voice_rag.rag.reranker import RerankingRetriever
from voice_rag.rag.sparse_retriever import BM25Index, SparseRetriever
from voice_rag.rag.types import Chunk, IngestionReport, RetrievedChunk
from voice_rag.rag.vector_store import LocalVectorStore
from voice_rag.utils.logging import get_logger

logger = get_logger(__name__)


class RagPipeline:
    """Ingestion + dense/sparse/hybrid retrieval, backed by a
    `LocalVectorStore` (dense) and a `BM25Index` (sparse) that are always
    populated together from the same chunks, so they never drift out of
    sync (see `docs/development/rag_development.md`)."""

    def __init__(
        self,
        config: RagConfig | None = None,
        embedder: EmbeddingProvider | None = None,
        store: LocalVectorStore | None = None,
        sparse_index: BM25Index | None = None,
    ):
        # Explicit `is None` checks, not `x or default()`: `LocalVectorStore`
        # (and `BM25Index`/`RagPipeline` itself) define `__len__`, so an
        # empty-but-valid instance the caller passed in would be falsy and
        # get silently replaced by `or`.
        self.config = config if config is not None else RagConfig()
        self.embedder = embedder if embedder is not None else self.config.build_embedder()
        self.store = store if store is not None else LocalVectorStore()

        if sparse_index is not None:
            self.sparse_index = sparse_index
        else:
            self.sparse_index = BM25Index(k1=self.config.bm25_k1, b=self.config.bm25_b)
            if len(self.store) > 0:
                # `store` was passed in already populated (e.g. from
                # `RagPipeline.load()`) but no sparse index was — rebuild
                # it from the store's own chunks rather than requiring a
                # second persistence format.
                self.sparse_index.add(
                    [Chunk(**c.model_dump(exclude={"embedding"})) for c in self.store.chunks()]
                )

        self.dense_retriever = DenseRetriever(self.store, self.embedder, self.config)
        self.sparse_retriever = SparseRetriever(self.sparse_index, self.config)
        self.hybrid_retriever = HybridRetriever(
            self.dense_retriever, self.sparse_retriever, self.config
        )
        self.reranking_retriever = RerankingRetriever(self.hybrid_retriever, self.config)

    def ingest(self, paths: list[str | Path]) -> IngestionReport:
        """Parse, chunk, embed, and index `paths` into both the dense
        store and the sparse index. Files that fail to parse are skipped
        (and logged), not fatal to the batch."""
        start = time.perf_counter()

        documents, skipped = parse_documents(paths)

        chunks = []
        for document in documents:
            chunks.extend(
                chunk_document(
                    document,
                    strategy=self.config.chunking_strategy,
                    chunk_size=self.config.chunk_size,
                    chunk_overlap=self.config.chunk_overlap,
                )
            )

        if chunks:
            embeddings = self.embedder.embed_documents([c.text for c in chunks])
            self.store.add(chunks, embeddings)
            self.sparse_index.add(chunks)

        duration_ms = (time.perf_counter() - start) * 1000
        report = IngestionReport(
            documents_ingested=len(documents),
            chunks_created=len(chunks),
            embedding_dimension=self.embedder.dimension,
            duration_ms=duration_ms,
            skipped=skipped,
        )
        logger.info(
            "ingestion complete documents=%d chunks=%d duration_ms=%.1f skipped=%d",
            report.documents_ingested,
            report.chunks_created,
            report.duration_ms,
            len(report.skipped),
        )
        return report

    # -- Dense (unchanged Phase 1 behavior; metadata_filter is additive) --

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Dense-only retrieval. Kept as the default `retrieve()` name and
        signature-compatible with Phase 1 — existing callers are
        unaffected; `metadata_filter` is a new optional parameter."""
        return self.dense_retriever.retrieve(
            query, top_k=top_k, score_threshold=score_threshold, metadata_filter=metadata_filter
        )

    async def aretrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        return await self.dense_retriever.aretrieve(
            query, top_k=top_k, score_threshold=score_threshold, metadata_filter=metadata_filter
        )

    # -- Sparse (BM25) --

    def retrieve_sparse(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        return self.sparse_retriever.retrieve(
            query, top_k=top_k, score_threshold=score_threshold, metadata_filter=metadata_filter
        )

    async def aretrieve_sparse(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        return await self.sparse_retriever.aretrieve(
            query, top_k=top_k, score_threshold=score_threshold, metadata_filter=metadata_filter
        )

    # -- Hybrid (dense + sparse, RRF-fused) --

    def retrieve_hybrid(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Sequential dense-then-sparse + RRF fusion. Prefer
        `aretrieve_hybrid` for the concurrent (`asyncio.gather`) path."""
        return self.hybrid_retriever.retrieve(
            query, top_k=top_k, score_threshold=score_threshold, metadata_filter=metadata_filter
        )

    async def aretrieve_hybrid(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Concurrent dense + sparse retrieval, RRF-fused. The final
        returned list is the evidence handed to the LLM for grounding."""
        return await self.hybrid_retriever.aretrieve(
            query, top_k=top_k, score_threshold=score_threshold, metadata_filter=metadata_filter
        )

    # -- Reranked (hybrid retrieval + lexical second-stage rescoring) --

    def retrieve_reranked(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Hybrid retrieval (sequential dense-then-sparse + RRF) over a
        wider pool (`RagConfig.rerank_pool_size`), reranked with a cheap
        lexical second-stage pass and truncated to `top_k`. See
        `rag/reranker.py` and `docs/adr/0003-lexical-reranking.md`."""
        return self.reranking_retriever.retrieve(
            query, top_k=top_k, score_threshold=score_threshold, metadata_filter=metadata_filter
        )

    async def aretrieve_reranked(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Concurrent (`asyncio.gather`) dense + sparse retrieval, RRF-fused,
        then reranked. See `retrieve_reranked`."""
        return await self.reranking_retriever.aretrieve(
            query, top_k=top_k, score_threshold=score_threshold, metadata_filter=metadata_filter
        )

    def save(self, path: str | Path) -> None:
        """Persists the dense store only. The sparse index is rebuilt from
        it on `load()` (same chunks, same source of truth — no second
        persistence format to keep in sync)."""
        self.store.save(path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        config: RagConfig | None = None,
        embedder: EmbeddingProvider | None = None,
    ) -> RagPipeline:
        """Restore a pipeline from a previously `save()`d vector store.
        The sparse (BM25) index is rebuilt from the same reloaded chunks.

        `config`/`embedder` must be compatible with the store that was
        saved (same embedding dimension) — retrieval-time queries are
        embedded fresh, ingestion is not repeated.
        """
        store = LocalVectorStore.load(path)
        return cls(config=config, embedder=embedder, store=store)

    def __len__(self) -> int:
        return len(self.store)
