"""Local vector storage.

Brute-force cosine similarity over an in-memory dict, with JSONL
persistence to disk. This is deliberately the "local" store for the
standalone foundation phase — O(n) search is fine at foundation scale (up
to low tens of thousands of chunks); swapping in a real vector DB
(Qdrant, per `Settings.vector_db_provider`) is a Phase 2 concern behind
the same `search()` shape, not a rewrite of the retrieval logic above it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from voice_rag.rag.filtering import MetadataFilter, matches_filter
from voice_rag.rag.types import Chunk, EmbeddedChunk
from voice_rag.utils.logging import get_logger

logger = get_logger(__name__)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"embedding dimension mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class LocalVectorStore:
    """In-memory embedded-chunk store with brute-force cosine search."""

    def __init__(self) -> None:
        self._chunks: dict[str, EmbeddedChunk] = {}

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(f"got {len(chunks)} chunks but {len(embeddings)} embeddings")
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            self._chunks[chunk.id] = EmbeddedChunk(**chunk.model_dump(), embedding=embedding)

    def search(
        self,
        query_embedding: list[float],
        top_k: int,
        score_threshold: float = 0.0,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Return up to `top_k` `(chunk, cosine_score)` pairs, highest score
        first, excluding anything below `score_threshold`.

        `metadata_filter` narrows the candidate set *before* scoring (see
        `filtering.py`), not after top-k truncation.
        """
        candidates = (
            chunk for chunk in self._chunks.values() if matches_filter(chunk, metadata_filter)
        )
        scored = [
            (chunk, _cosine_similarity(query_embedding, chunk.embedding)) for chunk in candidates
        ]
        scored = [(c, s) for c, s in scored if s >= score_threshold]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def clear(self) -> None:
        self._chunks.clear()

    def __len__(self) -> int:
        return len(self._chunks)

    def chunks(self) -> list[EmbeddedChunk]:
        """All stored chunks (with embeddings), insertion order.

        Used to rebuild a `BM25Index` from the same source of truth after
        `RagPipeline.load()`, so dense and sparse indices never drift out
        of sync (see `docs/development/rag_development.md`).
        """
        return list(self._chunks.values())

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for chunk in self._chunks.values():
                f.write(chunk.model_dump_json())
                f.write("\n")
        logger.info("saved vector store path=%s chunks=%d", path, len(self._chunks))

    @classmethod
    def load(cls, path: str | Path) -> LocalVectorStore:
        store = cls()
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                chunk = EmbeddedChunk(**data)
                store._chunks[chunk.id] = chunk
        logger.info("loaded vector store path=%s chunks=%d", path, len(store))
        return store
