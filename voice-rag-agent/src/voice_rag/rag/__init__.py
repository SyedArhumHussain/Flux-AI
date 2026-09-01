"""Standalone RAG pipeline: parsing, chunking, embeddings, local vector
storage, dense retrieval, sparse (BM25) retrieval, and RRF-fused hybrid
retrieval — independent of LiveKit, FastAPI, and LangGraph. See
`docs/adr/0001-standalone-rag-foundation.md` and
`docs/adr/0002-hybrid-rrf-retrieval.md`.

`voice_rag.rag.retriever` (the `Retriever` Protocol + `NotImplementedRetriever`)
is a separate, untouched module: the reserved integration seam for
`agents/graph.py`. Wiring hybrid retrieval into it (and into
`AgentState`) is still out of scope here — see the ADR. Nothing in this
package imports it.
"""

from __future__ import annotations

from voice_rag.rag.chunking import ChunkingStrategy, chunk_document
from voice_rag.rag.config import RagConfig
from voice_rag.rag.dense_retriever import DenseRetriever
from voice_rag.rag.embeddings import (
    EmbeddingProvider,
    LocalHashingEmbeddingProvider,
    OpenAIEmbeddingProvider,
)
from voice_rag.rag.filtering import MetadataFilter, matches_filter
from voice_rag.rag.hybrid_retriever import HybridRetriever, deduplicate, reciprocal_rank_fusion
from voice_rag.rag.ingestion import ingest_documents
from voice_rag.rag.parsing import parse_document, parse_documents
from voice_rag.rag.pipeline import RagPipeline
from voice_rag.rag.reranker import RerankingRetriever, lexical_score, rerank
from voice_rag.rag.sparse_retriever import BM25Index, SparseRetriever
from voice_rag.rag.types import Chunk, Document, IngestionReport, RetrievedChunk
from voice_rag.rag.vector_store import LocalVectorStore

__all__ = [
    "ChunkingStrategy",
    "chunk_document",
    "RagConfig",
    "DenseRetriever",
    "BM25Index",
    "SparseRetriever",
    "HybridRetriever",
    "reciprocal_rank_fusion",
    "deduplicate",
    "RerankingRetriever",
    "rerank",
    "lexical_score",
    "MetadataFilter",
    "matches_filter",
    "EmbeddingProvider",
    "LocalHashingEmbeddingProvider",
    "OpenAIEmbeddingProvider",
    "ingest_documents",
    "parse_document",
    "parse_documents",
    "RagPipeline",
    "Chunk",
    "Document",
    "IngestionReport",
    "RetrievedChunk",
    "LocalVectorStore",
]
