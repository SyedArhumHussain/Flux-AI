"""Shared data types for `voice_rag.cache`.

Deliberately small and framework-agnostic (no `langgraph` import), same
spirit as `rag/types.py`. `CachedResponse` mirrors the fields
`agents.state.AgentState` cares about (`response_text`,
`response_is_grounded`, `retrieved_chunks`) so `manager.py` can write a
cache hit straight back into graph state with no translation step.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from voice_rag.agents.state import RetrievedChunk


@dataclass(frozen=True)
class CachedResponse:
    """One cached turn outcome — what `cache_lookup_node`/`cache_store_node`
    (`agents/graph.py`) read and write. `created_at`/`expires_at` are
    `time.monotonic()` timestamps, not wall-clock — consistent with
    `utils/latency.py:LatencyTracker`, and immune to system clock changes.
    """

    query: str
    response_text: str
    response_is_grounded: bool
    retrieved_chunks: list[RetrievedChunk]
    created_at: float
    expires_at: float

    def is_expired(self, now: float | None = None) -> bool:
        return (now if now is not None else time.monotonic()) >= self.expires_at


@dataclass
class CacheMetrics:
    """Hit/miss/eviction counters for one cache tier. Each of
    `SessionCache`/`ResponseCache`/`SemanticCache` owns one instance;
    `CacheManager.metrics()` aggregates them for observability — the
    task's explicit "metrics tracking (hits, misses, evictions)" ask.
    """

    hits: int = 0
    misses: int = 0
    sets: int = 0
    evictions: int = 0
    expirations: int = 0

    @property
    def total_lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        total = self.total_lookups
        return self.hits / total if total else 0.0

    def record_hit(self) -> None:
        self.hits += 1

    def record_miss(self) -> None:
        self.misses += 1

    def record_set(self) -> None:
        self.sets += 1

    def record_eviction(self, *, expired: bool = False) -> None:
        self.evictions += 1
        if expired:
            self.expirations += 1

    def as_dict(self) -> dict[str, float | int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "sets": self.sets,
            "evictions": self.evictions,
            "expirations": self.expirations,
            "hit_rate": self.hit_rate,
        }


@dataclass(frozen=True)
class CacheLookupResult:
    """What `CacheManager.lookup_response()` returns on a hit — `tier`
    ("l2" | "l3") and `similarity` (1.0 for an exact L2 match, the
    cosine score for an L3 match) are diagnostic, surfaced into
    `AgentState` for observability the same way `RouteDecision`'s
    diagnostic fields are (`agents/router.py`)."""

    response: CachedResponse
    tier: str
    similarity: float


__all__ = [
    "CachedResponse",
    "CacheMetrics",
    "CacheLookupResult",
]
