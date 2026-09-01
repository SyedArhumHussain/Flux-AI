"""L2 Response Cache: exact-match, deterministic, TTL'd.

Keyed by `(namespace, normalized_query)` — normalization (`_normalize`)
reuses the same lowercase/strip-punctuation shape
`agents/router.py:_normalize` uses, so "What is your return policy?" and
"what is your return policy" hit the same entry. This is the *first*
tier `CacheManager.lookup_response()` tries (`manager.py`): a hash lookup
is cheaper and more precise than L3's embedding scan, so an exact repeat
never pays similarity-scoring cost.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict
from dataclasses import dataclass

from voice_rag.cache.types import CachedResponse, CacheMetrics


def normalize_query(text: str) -> str:
    """Lowercase, strip surrounding whitespace, and drop trailing
    sentence punctuation — same normalization shape as
    `agents/router.py:_normalize`, kept separate (not imported) because
    this module has no reason to depend on `agents/`."""
    return re.sub(r"[.!?]+$", "", text.strip().lower())


def _cache_key(namespace: str, query: str) -> str:
    normalized = normalize_query(query)
    digest = hashlib.blake2b(normalized.encode("utf-8"), digest_size=16).hexdigest()
    return f"{namespace}:{digest}"


@dataclass
class ResponseCache:
    """Bounded, TTL'd exact-match cache.

    Eviction: lazy TTL expiry on access, plus a hard `max_entries` cap
    (global, not per-namespace — namespace isolation is enforced by the
    key including `namespace`, not by separate storage per namespace)
    enforced via LRU (`OrderedDict.move_to_end`/`popitem(last=False)`).
    """

    ttl_seconds: float = 600.0
    max_entries: int = 2000

    def __post_init__(self) -> None:
        if self.ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if self.max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._entries: OrderedDict[str, CachedResponse] = OrderedDict()
        self.metrics = CacheMetrics()

    def get(self, namespace: str, query: str, *, now: float | None = None) -> CachedResponse | None:
        now = now if now is not None else time.monotonic()
        key = _cache_key(namespace, query)
        entry = self._entries.get(key)
        if entry is None:
            self.metrics.record_miss()
            return None
        if entry.is_expired(now):
            del self._entries[key]
            self.metrics.record_eviction(expired=True)
            self.metrics.record_miss()
            return None
        self._entries.move_to_end(key)
        self.metrics.record_hit()
        return entry

    def set(
        self,
        namespace: str,
        query: str,
        response: CachedResponse,
        *,
        now: float | None = None,
    ) -> None:
        now = now if now is not None else time.monotonic()
        key = _cache_key(namespace, query)
        self._entries[key] = response
        self._entries.move_to_end(key)
        self.metrics.record_set()
        self._evict_over_capacity()

    def _evict_over_capacity(self) -> None:
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
            self.metrics.record_eviction(expired=False)

    def invalidate(self, namespace: str, query: str) -> None:
        self._entries.pop(_cache_key(namespace, query), None)

    def invalidate_namespace(self, namespace: str) -> None:
        prefix = f"{namespace}:"
        for key in [k for k in self._entries if k.startswith(prefix)]:
            del self._entries[key]

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
