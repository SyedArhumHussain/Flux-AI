"""`CacheManager`: the single seam `agents/graph.py` calls into.

Mirrors `rag/retriever.py:build_retriever`/`get_retriever()` and
`llm/providers.py:build_llm_provider`/`get_llm_provider()`'s
factory-plus-`@lru_cache` pair exactly: `build_cache_manager(config)` is
the plain constructor tests use with arbitrary config,
`get_cache_manager()` is the process-wide cached instance `graph.py`
actually calls, built once (never inside a hot-path node).
"""

from __future__ import annotations

import time
from functools import lru_cache
from typing import Any

from voice_rag.agents.state import RetrievedChunk
from voice_rag.cache.config import CacheConfig
from voice_rag.cache.response_cache import ResponseCache
from voice_rag.cache.semantic_cache import SemanticCache
from voice_rag.cache.session_cache import SessionCache
from voice_rag.cache.types import CachedResponse, CacheLookupResult
from voice_rag.config import get_settings
from voice_rag.utils.logging import get_logger

logger = get_logger(__name__)


class CacheManager:
    """Ties L1/L2/L3 together behind the one API `agents/graph.py` needs:

    - `lookup_response()`: L2 (exact) first, then L3 (semantic) — the
      task's "pre-retrieval hot path" seam (`cache_lookup_node`).
    - `store_response()`: writes a fresh turn's outcome into L2 *and*
      L3, so a future exact repeat and a future paraphrase both have a
      chance to hit (`cache_store_node`).
    - `record_turn()`: appends to L1 session history — called on every
      RAG-route turn, hit or miss, independent of whether the response
      cache tiers had anything to say.
    """

    def __init__(self, config: CacheConfig):
        self.config = config
        self.session = SessionCache(
            ttl_seconds=config.session_ttl_seconds,
            max_turns=config.session_max_turns,
            max_sessions=config.session_max_sessions,
        )
        self.responses = ResponseCache(
            ttl_seconds=config.response_ttl_seconds,
            max_entries=config.response_max_entries,
        )
        self.semantic = SemanticCache(
            config.build_semantic_embedder(),
            threshold=config.semantic_similarity_threshold,
            ttl_seconds=config.semantic_ttl_seconds,
            max_entries_per_namespace=config.semantic_max_entries,
        )

    def _namespace(self, namespace: str | None) -> str:
        return namespace or self.config.default_namespace

    def lookup_response(
        self, query: str, *, namespace: str | None = None
    ) -> CacheLookupResult | None:
        """L2 first (cheap, exact, deterministic), L3 only on an L2
        miss. An L2 hit never touches L3 — trying the cheapest,
        highest-precision tier first is the point of a tiered cache."""
        if not self.config.enabled or not query:
            return None
        ns = self._namespace(namespace)

        exact = self.responses.get(ns, query)
        if exact is not None:
            return CacheLookupResult(response=exact, tier="l2", similarity=1.0)

        semantic_hit = self.semantic.get(ns, query)
        if semantic_hit is not None:
            response, score = semantic_hit
            return CacheLookupResult(response=response, tier="l3", similarity=score)

        return None

    def store_response(
        self,
        query: str,
        response_text: str,
        response_is_grounded: bool,
        retrieved_chunks: list[RetrievedChunk],
        *,
        namespace: str | None = None,
    ) -> None:
        """Write a fresh turn's outcome into L2 and L3. Callers
        (`cache_store_node`) should only call this for **grounded**
        responses — see `docs/adr/0007-multi-tier-caching.md`: caching a
        refusal or a generation failure risks serving a stale negative
        after the knowledge base is updated, so that gate lives at the
        call site, not silently inside this method."""
        if not self.config.enabled or not query:
            return
        ns = self._namespace(namespace)
        now = time.monotonic()
        cached = CachedResponse(
            query=query,
            response_text=response_text,
            response_is_grounded=response_is_grounded,
            retrieved_chunks=list(retrieved_chunks),
            created_at=now,
            expires_at=now + self.config.response_ttl_seconds,
        )
        self.responses.set(ns, query, cached, now=now)
        # L3 has its own TTL/expiry, independent of the CachedResponse's
        # own `expires_at` (which reflects L2's TTL) — set() below stamps
        # the entry's *own* expiry from `semantic_ttl_seconds`.
        self.semantic.set(ns, query, cached, now=now)

    def record_turn(
        self,
        session_id: str,
        query: str,
        response_text: str,
        *,
        namespace: str | None = None,
    ) -> None:
        if not self.config.enabled or not session_id:
            return
        ns = self._namespace(namespace)
        self.session.append_turn(ns, session_id, {"query": query, "response": response_text})

    def get_cached_tool_output(
        self, session_id: str, tool_name: str, args_key: str, *, namespace: str | None = None
    ) -> Any | None:
        """L1 tool-output read-through — closes the gap
        `docs/adr/0007-multi-tier-caching.md` flagged ("tool-output API
        has no writer yet"): `agents/graph.py:tool_node`
        (`docs/adr/0008-tool-architecture.md`) checks this before running
        a tool, so a repeated identical call within the same session
        skips execution (and its timeout/retry cost) entirely. `Any`, not
        a `cache`-specific type: the value is a `tools.types.ToolResult`,
        but `cache/` deliberately doesn't depend on `tools/` (the
        reverse dependency — `tools/` depending on `cache/` — is fine and
        is what `tool_node` does)."""
        if not self.config.enabled or not session_id:
            return None
        ns = self._namespace(namespace)
        return self.session.get_tool_output(ns, session_id, tool_name, args_key)

    def cache_tool_output(
        self,
        session_id: str,
        tool_name: str,
        args_key: str,
        value: Any,
        *,
        namespace: str | None = None,
    ) -> None:
        if not self.config.enabled or not session_id:
            return
        ns = self._namespace(namespace)
        self.session.set_tool_output(ns, session_id, tool_name, args_key, value)

    # -- Invalidation ----------------------------------------------------

    def invalidate_session(self, session_id: str, *, namespace: str | None = None) -> None:
        self.session.invalidate_session(self._namespace(namespace), session_id)

    def invalidate_namespace(self, namespace: str) -> None:
        """Explicit invalidation across all three tiers for one
        namespace/tenant — e.g. after re-ingesting that tenant's
        knowledge base, so stale L2/L3 entries can't outlive the TTL."""
        self.session.invalidate_namespace(namespace)
        self.responses.invalidate_namespace(namespace)
        self.semantic.invalidate_namespace(namespace)

    def clear_all(self) -> None:
        self.session.clear()
        self.responses.clear()
        self.semantic.clear()

    # -- Observability -----------------------------------------------------

    def metrics(self) -> dict[str, dict[str, float | int]]:
        return {
            "l1_session": self.session.metrics.as_dict(),
            "l2_response": self.responses.metrics.as_dict(),
            "l3_semantic": self.semantic.metrics.as_dict(),
        }


def build_cache_manager(config: CacheConfig | None = None) -> CacheManager:
    """Construct a `CacheManager` from `config` (or `CacheConfig.from_env()`
    if omitted). Plain, uncached — tests build fresh managers from
    arbitrary config; `get_cache_manager()` below is what `graph.py` uses."""
    resolved = config if config is not None else CacheConfig.from_env()
    logger.info(
        "cache manager: enabled=%s namespace=%s semantic_threshold=%.2f",
        resolved.enabled,
        resolved.default_namespace,
        resolved.semantic_similarity_threshold,
    )
    return CacheManager(resolved)


@lru_cache
def get_cache_manager() -> CacheManager:
    """Process-wide cached manager, built once — mirrors
    `rag/retriever.py:get_retriever()` / `llm/providers.py:get_llm_provider()`.
    Call `get_cache_manager.cache_clear()` (as tests do) to force a
    rebuild against changed settings/env."""
    settings = get_settings()
    config = CacheConfig(
        enabled=settings.cache_enabled,
        default_namespace=settings.cache_default_namespace,
        session_ttl_seconds=settings.cache_session_ttl_seconds,
        session_max_turns=settings.cache_session_max_turns,
        session_max_sessions=settings.cache_session_max_sessions,
        response_ttl_seconds=settings.cache_response_ttl_seconds,
        response_max_entries=settings.cache_response_max_entries,
        semantic_ttl_seconds=settings.cache_semantic_ttl_seconds,
        semantic_max_entries=settings.cache_semantic_max_entries,
        semantic_embedding_dimension=settings.cache_semantic_dimension,
        semantic_similarity_threshold=settings.cache_semantic_threshold,
    )
    return build_cache_manager(config)
