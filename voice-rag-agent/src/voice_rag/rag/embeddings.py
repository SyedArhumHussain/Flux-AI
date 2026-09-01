"""Embedding generation.

`EmbeddingProvider` is a structural `Protocol` so the pipeline never
hard-couples to one vendor. Two implementations:

- `LocalHashingEmbeddingProvider`: deterministic, dependency-free feature
  hashing (bag-of-words -> fixed-dimension hashed vector, L2-normalized).
  Not a semantic embedding, but stable and offline — the default, and the
  only provider `tests/unit` may use (see AGENTS.md: unit tests stay
  network-free).
- `OpenAIEmbeddingProvider`: real semantic embeddings via the `openai`
  SDK, imported lazily. Matches `Settings.embedding_model`
  (`text-embedding-3-large` by default). Requires the `rag` extra and
  `OPENAI_API_KEY`; only exercised in `tests/integration` when a key is
  present.
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol

from voice_rag.rag.tokenize import tokenize

# Known embedding dimensions for common OpenAI models, used when the
# caller doesn't pin one explicitly.
_OPENAI_MODEL_DIMS = {
    "text-embedding-3-large": 3072,
    "text-embedding-3-small": 1536,
    "text-embedding-ada-002": 1536,
}


class EmbeddingProvider(Protocol):
    """Contract every embedding backend satisfies."""

    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of chunk texts (ingestion time)."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string (retrieval time)."""
        ...


class LocalHashingEmbeddingProvider:
    """Deterministic, offline embedding via the hashing trick.

    Each token (unigram + bigram) is hashed into one of `dimension` buckets
    and counted; the resulting vector is L2-normalized. Two texts that
    share vocabulary land closer in cosine space than two that don't —
    enough signal to unit-test retrieval ranking without any network
    dependency or trained model.
    """

    def __init__(self, dimension: int = 4096):
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension

    def _hash_index(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.dimension

    def _embed_one(self, text: str) -> list[float]:
        tokens = tokenize(text)
        grams = list(tokens) + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
        vector = [0.0] * self.dimension
        for gram in grams:
            vector[self._hash_index(gram)] += 1.0
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            return vector
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class OpenAIEmbeddingProvider:
    """Real embeddings via OpenAI's embeddings API.

    The `openai` package is imported lazily (only when this class is
    instantiated) so importing `voice_rag.rag` never requires it. Network
    calls happen only inside `embed_documents`/`embed_query`, not at
    construction, so building this provider without an API key set doesn't
    fail until it's actually used.
    """

    def __init__(self, model: str = "text-embedding-3-large", api_key: str | None = None):
        try:
            import openai  # noqa: F401
        except ImportError as exc:  # pragma: no cover - exercised only without openai
            raise ImportError(
                "OpenAIEmbeddingProvider requires the 'openai' package. "
                "Install it with: pip install -e '.[rag]'"
            ) from exc

        self.model = model
        self.api_key = api_key
        self.dimension = _OPENAI_MODEL_DIMS.get(model, 1536)
        self._client = None

    def _get_client(self):
        if self._client is None:
            import openai

            self._client = openai.OpenAI(api_key=self.api_key)
        return self._client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._get_client().embeddings.create(model=self.model, input=texts)
        vectors = [item.embedding for item in response.data]
        if vectors:
            self.dimension = len(vectors[0])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
