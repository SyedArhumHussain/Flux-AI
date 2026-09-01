"""Retrieval configuration for the standalone RAG pipeline.

Deliberately independent of `voice_rag.config.Settings` (no import of it
here) so `voice_rag.rag` remains importable and testable on its own. When
this pipeline is wired into the LangGraph graph in Phase 2, bridge the two
at the call site (`RagConfig(top_k=settings.rag_top_k, ...)`) rather than
having this module reach into the app's global settings.
"""

from __future__ import annotations

import os

from pydantic import BaseModel, model_validator

from voice_rag.rag.chunking import ChunkingStrategy
from voice_rag.rag.embeddings import (
    EmbeddingProvider,
    LocalHashingEmbeddingProvider,
    OpenAIEmbeddingProvider,
)


class RagConfig(BaseModel):
    """Tunable knobs for chunking, embedding, and retrieval.

    Defaults intentionally mirror the existing `.env.example` conventions
    (`RAG_TOP_K=8`) so they read as consistent with the rest of the app,
    even though this module doesn't import `Settings` directly.
    """

    # Chunking
    chunk_size: int = 400  # approx. whitespace-delimited tokens per chunk
    chunk_overlap: int = 50
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.STRUCTURAL

    # Embeddings
    embedding_provider: str = "local"  # "local" | "openai"
    embedding_model: str = "text-embedding-3-large"  # used only for "openai"
    embedding_dimension: int = 4096  # used only for "local"; low dims collide too
    openai_api_key: str | None = None

    # Retrieval
    top_k: int = 8
    score_threshold: float = 0.0

    # Sparse (BM25) — see rag/sparse_retriever.py
    bm25_k1: float = 1.5  # term-frequency saturation
    bm25_b: float = 0.75  # length-normalization strength

    # Hybrid fusion (RRF) — see rag/hybrid_retriever.py
    rrf_k: int = 60  # standard RRF smoothing constant
    # Each of dense/sparse is asked for max(top_k * multiplier, min_candidate_k)
    # candidates *before* fusion, so a chunk ranked highly by only one
    # method still gets a fair shot at making the final top_k.
    hybrid_candidate_multiplier: int = 4
    hybrid_min_candidate_k: int = 20
    # Jaccard token-overlap threshold above which a lower-ranked fused
    # result is treated as a near-duplicate of one already kept and
    # dropped. 1.0 effectively disables it (only exact-text duplicates,
    # which fusion already merges by chunk id, are removed).
    dedup_similarity_threshold: float = 0.92

    # Reranking (lexical, second-stage) — see rag/reranker.py and
    # docs/adr/0003-lexical-reranking.md. Targets MRR (rank precision),
    # not Hit Rate (recall): it only reorders an already-fetched pool.
    # How many candidates the base retriever is asked for before
    # reranking + truncating to the caller's requested top_k.
    rerank_pool_size: int = 20
    # Blend weight between the pool-normalized original score and the
    # pool-normalized lexical score. 0.0 = rerank is a no-op (original
    # order preserved); 1.0 = lexical score alone decides order.
    rerank_weight: float = 0.5
    # Extra weight on query-term coverage of a chunk's heading_path
    # (vs. its body text) within the lexical score.
    rerank_heading_weight: float = 0.5
    # Flat bonus when the query appears as a contiguous token
    # subsequence of the chunk text.
    rerank_phrase_bonus: float = 0.25

    @model_validator(mode="after")
    def _validate_chunking(self) -> RagConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be < chunk_size ({self.chunk_size})"
            )
        if self.embedding_provider not in {"local", "openai"}:
            raise ValueError(
                f"embedding_provider must be 'local' or 'openai', got {self.embedding_provider!r}"
            )
        if self.rrf_k <= 0:
            raise ValueError(f"rrf_k must be positive, got {self.rrf_k}")
        if not (0.0 < self.dedup_similarity_threshold <= 1.0):
            raise ValueError(
                "dedup_similarity_threshold must be in (0.0, 1.0], got "
                f"{self.dedup_similarity_threshold}"
            )
        if self.bm25_k1 < 0:
            raise ValueError(f"bm25_k1 must be >= 0, got {self.bm25_k1}")
        if not (0.0 <= self.bm25_b <= 1.0):
            raise ValueError(f"bm25_b must be in [0.0, 1.0], got {self.bm25_b}")
        if self.rerank_pool_size <= 0:
            raise ValueError(f"rerank_pool_size must be positive, got {self.rerank_pool_size}")
        if not (0.0 <= self.rerank_weight <= 1.0):
            raise ValueError(f"rerank_weight must be in [0.0, 1.0], got {self.rerank_weight}")
        if self.rerank_heading_weight < 0:
            raise ValueError(
                f"rerank_heading_weight must be >= 0, got {self.rerank_heading_weight}"
            )
        if self.rerank_phrase_bonus < 0:
            raise ValueError(f"rerank_phrase_bonus must be >= 0, got {self.rerank_phrase_bonus}")
        return self

    @classmethod
    def from_env(cls) -> RagConfig:
        """Build a config from environment variables, falling back to
        defaults for anything unset. Reads plain `os.environ` rather than
        `pydantic-settings`/`.env` parsing to avoid coupling to
        `voice_rag.config`."""
        kwargs: dict[str, object] = {}
        if (v := os.getenv("RAG_CHUNK_SIZE")) is not None:
            kwargs["chunk_size"] = int(v)
        if (v := os.getenv("RAG_CHUNK_OVERLAP")) is not None:
            kwargs["chunk_overlap"] = int(v)
        if (v := os.getenv("RAG_CHUNKING_STRATEGY")) is not None:
            kwargs["chunking_strategy"] = v
        if (v := os.getenv("RAG_EMBEDDING_PROVIDER")) is not None:
            kwargs["embedding_provider"] = v
        if (v := os.getenv("EMBEDDING_MODEL")) is not None:
            kwargs["embedding_model"] = v
        if (v := os.getenv("RAG_TOP_K")) is not None:
            kwargs["top_k"] = int(v)
        if (v := os.getenv("RAG_SCORE_THRESHOLD")) is not None:
            kwargs["score_threshold"] = float(v)
        if (v := os.getenv("OPENAI_API_KEY")) is not None:
            kwargs["openai_api_key"] = v
        if (v := os.getenv("RAG_BM25_K1")) is not None:
            kwargs["bm25_k1"] = float(v)
        if (v := os.getenv("RAG_BM25_B")) is not None:
            kwargs["bm25_b"] = float(v)
        if (v := os.getenv("RAG_RRF_K")) is not None:
            kwargs["rrf_k"] = int(v)
        if (v := os.getenv("RAG_HYBRID_CANDIDATE_MULTIPLIER")) is not None:
            kwargs["hybrid_candidate_multiplier"] = int(v)
        if (v := os.getenv("RAG_HYBRID_MIN_CANDIDATE_K")) is not None:
            kwargs["hybrid_min_candidate_k"] = int(v)
        if (v := os.getenv("RAG_DEDUP_SIMILARITY_THRESHOLD")) is not None:
            kwargs["dedup_similarity_threshold"] = float(v)
        if (v := os.getenv("RAG_RERANK_POOL_SIZE")) is not None:
            kwargs["rerank_pool_size"] = int(v)
        if (v := os.getenv("RAG_RERANK_WEIGHT")) is not None:
            kwargs["rerank_weight"] = float(v)
        if (v := os.getenv("RAG_RERANK_HEADING_WEIGHT")) is not None:
            kwargs["rerank_heading_weight"] = float(v)
        if (v := os.getenv("RAG_RERANK_PHRASE_BONUS")) is not None:
            kwargs["rerank_phrase_bonus"] = float(v)
        return cls(**kwargs)

    def build_embedder(self) -> EmbeddingProvider:
        """Construct the configured embedding provider."""
        if self.embedding_provider == "openai":
            return OpenAIEmbeddingProvider(model=self.embedding_model, api_key=self.openai_api_key)
        return LocalHashingEmbeddingProvider(dimension=self.embedding_dimension)
