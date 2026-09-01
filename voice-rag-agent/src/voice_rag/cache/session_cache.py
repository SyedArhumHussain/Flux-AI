"""L1 Session Cache: in-memory, per-session state.

Two things live here, both scoped to `(namespace, session_id)`:

- **Recent turns** (`get_history`/`append_turn`): a bounded window of the
  conversation so far — the natural home for the "conversation memory
  across turns" item `ROADMAP.md` Phase 3 still lists as open; this cache
  is where that future query-rewriting/condensation node would read from,
  not a replacement for building it.
- **Tool outputs** (`get_tool_output`/`set_tool_output`): a place to cache
  the result of a real tool call by `(tool_name, args_key)`, so a
  repeated "what's my order status" within the same call doesn't refire
  the same side-effect-free lookup. `agents/graph.py:tool_node` is still
  a stub (`ROADMAP.md` Phase 3/5), so nothing writes here yet in
  production — the API exists and is tested so the real tool-calling
  nodes have it ready, the same "component built, not yet exploited"
  pattern `tool_node` itself already is (ADR 0006).

Deliberately the *cheapest* tier: no hashing, no embedding, no scoring —
a session's own data, TTL'd and bounded so a long-abandoned call doesn't
leak memory forever.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from voice_rag.cache.types import CacheMetrics


@dataclass
class _SessionBucket:
    turns: list[dict[str, Any]] = field(default_factory=list)
    tool_outputs: dict[str, Any] = field(default_factory=dict)
    expires_at: float = 0.0


class SessionCache:
    """Per-`(namespace, session_id)` in-memory store.

    Eviction is two-pronged, same as `ResponseCache`/`SemanticCache`:
    lazy TTL expiry on access (a session not touched for
    `ttl_seconds` is gone next time anyone looks), plus a hard
    `max_sessions` cap enforced by evicting the least-recently-touched
    session (an `OrderedDict` used as an LRU, `move_to_end` on every
    touch) — without the cap, a caller that never hangs up (or a bug
    that never calls `invalidate_session`) grows this unboundedly.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = 1800.0,
        max_turns: int = 10,
        max_sessions: int = 1000,
    ):
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if max_turns <= 0:
            raise ValueError("max_turns must be positive")
        if max_sessions <= 0:
            raise ValueError("max_sessions must be positive")
        self.ttl_seconds = ttl_seconds
        self.max_turns = max_turns
        self.max_sessions = max_sessions
        self._buckets: OrderedDict[tuple[str, str], _SessionBucket] = OrderedDict()
        self.metrics = CacheMetrics()

    def _key(self, namespace: str, session_id: str) -> tuple[str, str]:
        return (namespace, session_id)

    def _get_live_bucket(self, key: tuple[str, str], *, now: float) -> _SessionBucket | None:
        bucket = self._buckets.get(key)
        if bucket is None:
            return None
        if now >= bucket.expires_at:
            del self._buckets[key]
            self.metrics.record_eviction(expired=True)
            return None
        self._buckets.move_to_end(key)
        return bucket

    def _touch_or_create(self, key: tuple[str, str], *, now: float) -> _SessionBucket:
        bucket = self._get_live_bucket(key, now=now)
        if bucket is not None:
            bucket.expires_at = now + self.ttl_seconds
            return bucket
        bucket = _SessionBucket(expires_at=now + self.ttl_seconds)
        self._buckets[key] = bucket
        self._buckets.move_to_end(key)
        self._evict_over_capacity()
        return bucket

    def _evict_over_capacity(self) -> None:
        while len(self._buckets) > self.max_sessions:
            self._buckets.popitem(last=False)  # oldest-touched, per OrderedDict/LRU above
            self.metrics.record_eviction(expired=False)

    # -- Recent turns --------------------------------------------------

    def append_turn(
        self, namespace: str, session_id: str, turn: dict[str, Any], *, now: float | None = None
    ) -> None:
        """Append one turn (arbitrary small dict — e.g. `{"query": ...,
        "response": ...}`) to this session's bounded history, evicting
        the oldest turn once `max_turns` is exceeded."""
        now = now if now is not None else time.monotonic()
        bucket = self._touch_or_create(self._key(namespace, session_id), now=now)
        bucket.turns.append(turn)
        if len(bucket.turns) > self.max_turns:
            del bucket.turns[: len(bucket.turns) - self.max_turns]
        self.metrics.record_set()

    def get_history(
        self, namespace: str, session_id: str, *, now: float | None = None
    ) -> list[dict[str, Any]]:
        """Return this session's turns, oldest first. Empty (a miss) for
        an unknown or expired session — never raises."""
        now = now if now is not None else time.monotonic()
        bucket = self._get_live_bucket(self._key(namespace, session_id), now=now)
        if bucket is None:
            self.metrics.record_miss()
            return []
        self.metrics.record_hit()
        return list(bucket.turns)

    # -- Tool outputs -----------------------------------------------------

    def set_tool_output(
        self,
        namespace: str,
        session_id: str,
        tool_name: str,
        args_key: str,
        value: Any,
        *,
        now: float | None = None,
    ) -> None:
        now = now if now is not None else time.monotonic()
        bucket = self._touch_or_create(self._key(namespace, session_id), now=now)
        bucket.tool_outputs[f"{tool_name}:{args_key}"] = value
        self.metrics.record_set()

    def get_tool_output(
        self,
        namespace: str,
        session_id: str,
        tool_name: str,
        args_key: str,
        *,
        now: float | None = None,
    ) -> Any | None:
        now = now if now is not None else time.monotonic()
        bucket = self._get_live_bucket(self._key(namespace, session_id), now=now)
        if bucket is None:
            self.metrics.record_miss()
            return None
        cache_key = f"{tool_name}:{args_key}"
        if cache_key not in bucket.tool_outputs:
            self.metrics.record_miss()
            return None
        self.metrics.record_hit()
        return bucket.tool_outputs[cache_key]

    # -- Invalidation -------------------------------------------------------

    def invalidate_session(self, namespace: str, session_id: str) -> None:
        self._buckets.pop(self._key(namespace, session_id), None)

    def invalidate_namespace(self, namespace: str) -> None:
        for key in [k for k in self._buckets if k[0] == namespace]:
            del self._buckets[key]

    def clear(self) -> None:
        self._buckets.clear()

    def __len__(self) -> int:
        return len(self._buckets)
