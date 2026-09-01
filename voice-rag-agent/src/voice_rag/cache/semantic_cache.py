"""L3 Semantic Cache: embedding-similarity matching for semantically
equivalent queries that don't hash-match `response_cache.py`'s exact
tier.

Same brute-force-scan design as `rag/vector_store.py:LocalVectorStore`
("O(n) search is fine at foundation scale") and the same embedding
provider family as `rag/embeddings.py`/`agents/router.py`'s similarity
tier — reused, not reimplemented, per this codebase's existing pattern.
Every entry is scoped to a namespace (tenant isolation: a lookup in
namespace A never scans namespace B's entries) and TTL'd/bounded the
same way `response_cache.py` is.

**On "semantic"**: the default embedder
(`CacheConfig.semantic_embedding_provider = "local"`) is
`LocalHashingEmbeddingProvider` — a dependency-free hashing trick, not a
trained semantic model. Like `agents/router.py`'s own similarity tier,
this is closer to a lexical-overlap detector than true paraphrase
matching; it catches word-order/phrasing variation that shares
vocabulary, not paraphrases with zero shared words. A real embedding API
(`semantic_embedding_provider = "openai"`) would be more accurate but
cannot meet the sub-5ms `cache_lookup` budget synchronously — see
`docs/adr/0007-multi-tier-caching.md` "Limits" for the honest tradeoff,
same category of gap ADR 0006 already flagged for the router.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass

from voice_rag.cache.types import CachedResponse, CacheMetrics
from voice_rag.rag.embeddings import EmbeddingProvider


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    # Both vectors come from the same L2-normalized embedder
    # (`LocalHashingEmbeddingProvider`/`OpenAIEmbeddingProvider` both
    # normalize), so a plain dot product is the cosine similarity —
    # same shortcut `agents/router.py:_cosine_similarity` takes.
    return sum(x * y for x, y in zip(a, b, strict=True))


@dataclass
class _SemanticEntry:
    response: CachedResponse
    vector: list[float]
    expires_at: float


class SemanticCache:
    """Per-namespace, bounded, TTL'd embedding-similarity cache.

    `max_entries` is enforced **per namespace** (unlike `ResponseCache`'s
    global cap) via a per-namespace LRU: this tier's whole purpose is
    catching phrasing variation *within* a tenant's own query
    distribution, so one busy namespace shouldn't be able to starve
    another's semantic cache capacity — tenant isolation extends to
    capacity here, not just to key scoping.
    """

    def __init__(
        self,
        embedder: EmbeddingProvider,
        *,
        threshold: float,
        ttl_seconds: float = 600.0,
        max_entries_per_namespace: int = 128,
    ):
        if not (0.0 < threshold <= 1.0):
            raise ValueError(f"threshold must be in (0.0, 1.0], got {threshold}")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if max_entries_per_namespace <= 0:
            raise ValueError("max_entries_per_namespace must be positive")
        self.embedder = embedder
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries_per_namespace = max_entries_per_namespace
        self._by_namespace: dict[str, OrderedDict[str, _SemanticEntry]] = {}
        self.metrics = CacheMetrics()

    def _bucket(self, namespace: str) -> OrderedDict[str, _SemanticEntry]:
        return self._by_namespace.setdefault(namespace, OrderedDict())

    def _prune_expired(self, namespace: str, *, now: float) -> None:
        bucket = self._by_namespace.get(namespace)
        if not bucket:
            return
        expired_keys = [k for k, entry in bucket.items() if now >= entry.expires_at]
        for key in expired_keys:
            del bucket[key]
            self.metrics.record_eviction(expired=True)

    def get(
        self, namespace: str, query: str, *, now: float | None = None
    ) -> tuple[CachedResponse, float] | None:
        """Best-match lookup: embeds `query`, scans this namespace's live
        (non-expired) entries, and returns the highest-scoring one if it
        clears `self.threshold` — else `None` (a miss, not an error)."""
        now = now if now is not None else time.monotonic()
        self._prune_expired(namespace, now=now)
        bucket = self._by_namespace.get(namespace)
        if not bucket:
            self.metrics.record_miss()
            return None

        query_vector = self.embedder.embed_query(query)
        best_key: str | None = None
        best_score = -1.0
        for key, entry in bucket.items():
            score = _cosine_similarity(query_vector, entry.vector)
            if score > best_score:
                best_key, best_score = key, score

        if best_key is not None and best_score >= self.threshold:
            bucket.move_to_end(best_key)
            self.metrics.record_hit()
            return bucket[best_key].response, best_score

        self.metrics.record_miss()
        return None

    def set(
        self,
        namespace: str,
        query: str,
        response: CachedResponse,
        *,
        now: float | None = None,
    ) -> None:
        now = now if now is not None else time.monotonic()
        bucket = self._bucket(namespace)
        vector = self.embedder.embed_query(query)
        # Keyed by the raw query text: two near-duplicate phrasings both
        # get stored (unlike L2's normalized-hash key) — that's the
        # point of this tier, more candidates to match future
        # paraphrases against, up to the per-namespace cap below.
        bucket[query] = _SemanticEntry(
            response=response, vector=vector, expires_at=now + self.ttl_seconds
        )
        bucket.move_to_end(query)
        self.metrics.record_set()
        while len(bucket) > self.max_entries_per_namespace:
            bucket.popitem(last=False)
            self.metrics.record_eviction(expired=False)

    def invalidate_namespace(self, namespace: str) -> None:
        self._by_namespace.pop(namespace, None)

    def clear(self) -> None:
        self._by_namespace.clear()

    def __len__(self) -> int:
        return sum(len(bucket) for bucket in self._by_namespace.values())
