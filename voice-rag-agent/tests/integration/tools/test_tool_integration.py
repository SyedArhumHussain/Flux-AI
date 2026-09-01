"""Integration coverage for Phase 8 (Tool Architecture,
`docs/adr/0008-tool-architecture.md`): the real `ToolRegistry` and real
mock tools — not mocked further — exercised end to end through the
compiled graph. No real external provider needed (the two tools are
themselves the mocks, per the task); this is deeper end-to-end coverage
than `tests/unit/test_graph.py`'s tool tests: real multi-turn sessions,
real L1 cache reuse, real concurrent-turn behavior, and a realistic
transient-failure-then-recovery scenario via the real
`CustomerLookupTool`/`OrderStatusTool` fail-injection hooks (not a fake
test-double tool).
"""

from __future__ import annotations

import asyncio

import pytest

import voice_rag.agents.graph as graph_module
from voice_rag.agents.graph import compile_graph
from voice_rag.cache.manager import get_cache_manager
from voice_rag.config import get_settings
from voice_rag.tools.customer_lookup import CustomerLookupTool
from voice_rag.tools.order_status import OrderStatusTool
from voice_rag.tools.registry import ToolRegistry, get_tool_registry


@pytest.fixture
def graph():
    get_settings.cache_clear()
    get_cache_manager.cache_clear()
    get_tool_registry.cache_clear()
    try:
        yield compile_graph()
    finally:
        get_settings.cache_clear()
        get_cache_manager.cache_clear()
        get_tool_registry.cache_clear()


@pytest.mark.asyncio
async def test_order_status_route_end_to_end(graph):
    result = await graph.ainvoke(
        {"session_id": "s1", "user_transcript": "what's the status of order ORD-5001"}
    )
    assert result["route"] == "tool"
    assert result["tool_name"] == "order_status"
    assert result["tool_success"] is True
    assert result["response_is_grounded"] is True
    assert "shipped" in result["response_text"]


@pytest.mark.asyncio
async def test_customer_lookup_route_end_to_end(graph):
    result = await graph.ainvoke(
        {"session_id": "s1", "user_transcript": "look up customer account CUST-1002"}
    )
    assert result["tool_name"] == "customer_lookup"
    assert result["tool_success"] is True
    assert "Alex Chen" in result["response_text"]


@pytest.mark.asyncio
async def test_two_different_tools_in_the_same_session(graph):
    """Proves tool selection is per-turn, not sticky across a session."""
    order = await graph.ainvoke(
        {"session_id": "s1", "user_transcript": "what's the status of order ORD-5001"}
    )
    customer = await graph.ainvoke(
        {"session_id": "s1", "user_transcript": "look up customer account CUST-1001"}
    )
    assert order["tool_name"] == "order_status"
    assert customer["tool_name"] == "customer_lookup"


@pytest.mark.asyncio
async def test_l1_cache_reuse_across_repeated_calls_in_one_session(graph):
    query = "what's the status of order ORD-5002"
    first = await graph.ainvoke({"session_id": "s1", "user_transcript": query})
    second = await graph.ainvoke({"session_id": "s1", "user_transcript": query})

    assert first["latency_ms"]["tool_execution"] > 0
    assert second["latency_ms"]["tool_execution"] == 0.0
    assert second["response_text"] == first["response_text"]


@pytest.mark.asyncio
async def test_l1_cache_does_not_leak_across_sessions(graph):
    """The tool-output cache is per-`(namespace, session_id)`
    (`cache/session_cache.py`) — a different caller must not reuse
    another session's cached tool result, and must therefore pay the
    real execution cost again."""
    query = "what's the status of order ORD-5003"
    await graph.ainvoke({"session_id": "caller-a", "user_transcript": query})
    second = await graph.ainvoke({"session_id": "caller-b", "user_transcript": query})

    assert second["latency_ms"]["tool_execution"] > 0


@pytest.mark.asyncio
async def test_real_transient_failure_then_recovery_via_fail_injection(monkeypatch):
    """Uses the real `OrderStatusTool`'s own `fail_next_n_calls` hook
    (not a fake test-double class) to prove `execute_tool()`'s retry
    actually recovers a real tool from a real (if simulated) transient
    backend blip, through the full compiled graph."""
    registry = ToolRegistry()
    registry.register(OrderStatusTool(simulated_latency_seconds=0.0, fail_next_n_calls=1))
    registry.register(CustomerLookupTool(simulated_latency_seconds=0.0))

    get_settings.cache_clear()
    get_cache_manager.cache_clear()
    monkeypatch.setattr(graph_module, "get_tool_registry", lambda: registry)
    try:
        graph = compile_graph()
        result = await graph.ainvoke(
            {"session_id": "s1", "user_transcript": "what's the status of order ORD-5001"}
        )
        assert result["tool_success"] is True
        assert "shipped" in result["response_text"]
    finally:
        get_settings.cache_clear()
        get_cache_manager.cache_clear()


@pytest.mark.asyncio
async def test_concurrent_tool_turns_do_not_interfere(graph):
    """Multiple simultaneous tool calls (different sessions) must each
    get their own correct result — no shared mutable state leaking
    between concurrent `asyncio.gather`ed turns."""
    queries = {
        "s1": "what's the status of order ORD-5001",
        "s2": "look up customer account CUST-1001",
        "s3": "what's the status of order ORD-5002",
    }
    results = await asyncio.gather(
        *(graph.ainvoke({"session_id": sid, "user_transcript": q}) for sid, q in queries.items())
    )
    by_session = dict(zip(queries.keys(), results, strict=True))
    assert by_session["s1"]["tool_name"] == "order_status"
    assert "shipped" in by_session["s1"]["response_text"]
    assert by_session["s2"]["tool_name"] == "customer_lookup"
    assert "Jordan Rivera" in by_session["s2"]["response_text"]
    assert by_session["s3"]["tool_name"] == "order_status"
    assert "processing" in by_session["s3"]["response_text"]
