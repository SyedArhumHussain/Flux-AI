"""Shared state schema for the LangGraph conversation graph.

This is the single contract every node in `graph.py` reads from and writes
to. Keep it a flat, serializable TypedDict — LangGraph checkpoints this
state, and nested custom objects complicate persistence/replay.
"""

from __future__ import annotations

from typing import Any, TypedDict


class RetrievedChunk(TypedDict):
    """One passage returned by the Hybrid RAG retriever, with provenance.

    `source` is mandatory: every chunk fed into generation must be traceable
    back to a document so answers can be grounded and cited (see CLAUDE.md,
    "No fabricated information").
    """

    text: str
    source: str
    score: float


class AgentState(TypedDict, total=False):
    """Graph-wide state for a single conversational turn.

    Populated incrementally as the turn moves through the graph:
    transcript -> route -> (retrieval ->) generation -> speech. Retrieval
    only happens on the RAG route — see `agents/router.py`/`graph.py`'s
    conditional edges.
    """

    # Input
    session_id: str
    user_transcript: str
    # Tenant/namespace isolation for the multi-tier cache (cache/) — defaults
    # to Settings.cache_default_namespace when absent, see
    # agents/graph.py:cache_lookup_node. Not yet used for anything besides
    # caching (retrieval/generation are not multi-tenant-partitioned).
    namespace: str

    # Routing (Fast Router — the graph's entry node, agents/router.py)
    # `route` is one of Route.FAST/RAG/TOOL/FALLBACK's `.value` strings;
    # `route_confidence`/`route_method`/`route_pattern` are diagnostic,
    # not used for dispatch — see docs/adr/0006-fast-router.md.
    route: str
    route_confidence: float
    route_method: str
    route_pattern: str | None

    # Tool execution (tools/ — docs/adr/0008-tool-architecture.md). Set by
    # `agents/graph.py:tool_node`, TOOL route only. `tool_name` is `None`
    # when no registered tool matched the transcript (falls back to the
    # existing graceful deflection, unchanged from ADR 0006).
    tool_name: str | None
    tool_success: bool

    # Caching (cache/ — docs/adr/0007-multi-tier-caching.md). Set by
    # `agents/graph.py:cache_lookup_node` on the RAG route only; absent on
    # FAST/TOOL/FALLBACK turns, which never consult the cache.
    cache_hit: bool
    cache_tier: str | None  # "l2" | "l3" | None (miss)

    # Retrieval (Hybrid RAG)
    retrieved_chunks: list[RetrievedChunk]

    # Generation
    response_text: str
    response_is_grounded: bool

    # Conversation memory
    history: list[dict[str, Any]]

    # Diagnostics
    latency_ms: dict[str, float]
