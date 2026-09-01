"""Sparse (BM25) retrieval.

Pure-Python Okapi BM25 — no `rank-bm25` package dependency. Two reasons:

1. It mirrors the design already established for dense retrieval
   (`LocalHashingEmbeddingProvider` is dependency-free too), so
   `tests/unit` keeps working with only `pip install -e ".[dev]"`, no
   `rag` extra required, per `AGENTS.md`.
2. BM25 itself (~60 lines: term frequency, IDF, length normalization) is
   simple enough that hand-rolling it isn't the usual "don't reinvent a
   library" anti-pattern — see `docs/adr/0002-hybrid-rrf-retrieval.md`.

`BM25Index` uses the same tokenizer as `embeddings.py`'s local dense
provider (`tokenize.py`) so dense and sparse agree on what a "token" is.
"""

from __future__ import annotations

import asyncio
import math
from collections import Counter

from voice_rag.rag.config import RagConfig
from voice_rag.rag.filtering import MetadataFilter, matches_filter
from voice_rag.rag.tokenize import tokenize
from voice_rag.rag.types import Chunk, RetrievedChunk


class BM25Index:
    """Okapi BM25 over an evolving set of chunks, keyed by chunk id.

    `add()` overwrites by id (mirrors `LocalVectorStore.add()`), so
    re-ingesting the same document updates rather than duplicates it.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._chunks: dict[str, Chunk] = {}
        self._term_freqs: dict[str, Counter[str]] = {}
        self._doc_freq: Counter[str] = Counter()
        self._doc_len: dict[str, int] = {}

    def add(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            self._remove(chunk.id)
            tokens = tokenize(chunk.text)
            counts = Counter(tokens)
            self._chunks[chunk.id] = chunk
            self._term_freqs[chunk.id] = counts
            self._doc_len[chunk.id] = len(tokens)
            for term in counts:
                self._doc_freq[term] += 1

    def _remove(self, chunk_id: str) -> None:
        if chunk_id not in self._chunks:
            return
        counts = self._term_freqs.pop(chunk_id)
        for term in counts:
            self._doc_freq[term] -= 1
            if self._doc_freq[term] <= 0:
                del self._doc_freq[term]
        self._doc_len.pop(chunk_id, None)
        del self._chunks[chunk_id]

    def _avg_doc_len(self) -> float:
        if not self._doc_len:
            return 0.0
        return sum(self._doc_len.values()) / len(self._doc_len)

    def _idf(self, term: str) -> float:
        n = len(self._chunks)
        df = self._doc_freq.get(term, 0)
        # Standard Robertson-Sparck Jones IDF with +1 inside the log to
        # keep it non-negative even for terms in >50% of the corpus.
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(
        self,
        query: str,
        top_k: int,
        score_threshold: float = 0.0,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[tuple[Chunk, float]]:
        query_terms = set(tokenize(query))
        if not query_terms or not self._chunks:
            return []

        avg_len = self._avg_doc_len()
        scored: list[tuple[Chunk, float]] = []
        for chunk_id, chunk in self._chunks.items():
            if not matches_filter(chunk, metadata_filter):
                continue
            counts = self._term_freqs[chunk_id]
            doc_len = self._doc_len[chunk_id]
            score = 0.0
            for term in query_terms:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf(term)
                length_norm = (
                    self.k1 * (1 - self.b + self.b * doc_len / avg_len) if avg_len else 0.0
                )
                score += idf * (tf * (self.k1 + 1)) / (tf + length_norm)
            if score > 0:
                scored.append((chunk, score))

        scored = [(c, s) for c, s in scored if s >= score_threshold]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def __len__(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._chunks.clear()
        self._term_freqs.clear()
        self._doc_freq.clear()
        self._doc_len.clear()


class SparseRetriever:
    """BM25 retrieval — same call shape as `DenseRetriever` on purpose, so
    `HybridRetriever` can treat both uniformly."""

    def __init__(self, index: BM25Index, config: RagConfig | None = None):
        self.index = index
        self.config = config if config is not None else RagConfig()

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            return []

        resolved_top_k = top_k if top_k is not None else self.config.top_k
        resolved_threshold = (
            score_threshold if score_threshold is not None else self.config.score_threshold
        )
        results = self.index.search(
            query,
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
                method="sparse",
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
        """Async wrapper, off the event loop thread — see
        `DenseRetriever.aretrieve`; the point here is specifically so
        `HybridRetriever.aretrieve` can run this alongside dense retrieval
        via `asyncio.gather`."""
        return await asyncio.to_thread(
            self.retrieve, query, top_k, score_threshold, metadata_filter
        )
