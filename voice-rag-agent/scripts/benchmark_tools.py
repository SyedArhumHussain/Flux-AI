#!/usr/bin/env python
"""Tool execution latency benchmark — the task's explicit "measure the
graph overhead of routing to and executing a mock tool" ask.

Measures `agents/graph.py:tool_node()` with
`voice_rag.utils.latency.LatencyTracker` against the new `tool_execution`
stage budget (`configs/latency_budgets.yaml`, 200ms), the same way
`scripts/benchmark_router.py`/`scripts/benchmark_cache.py` measure their
own nodes. Also reports:

- Raw `execute_tool()` latency in isolation (no graph/`LatencyTracker`
  overhead), separating the node's own overhead (registry selection,
  Pydantic validation, cache check) from the execution wrapper's cost.
- Timeout enforcement: a hanging tool measured end to end through the
  full graph, proving the strict-timeout requirement holds under
  realistic node overhead, not just in `execute_tool()` isolation
  (`tests/unit/tools/test_execution.py` already covers that).
- Full-turn TOOL-route latency vs. FAST-route latency (the cheapest
  route) — the concrete "what does routing to a real tool cost, above
  the router's own near-zero overhead" number, the same comparison
  `scripts/benchmark_router.py` makes for FAST/TOOL/FALLBACK vs. RAG.

Usage:
    python scripts/benchmark_tools.py
    python scripts/benchmark_tools.py --runs 500
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time

import voice_rag.agents.graph as graph_module
from voice_rag.agents.graph import compile_graph, tool_node
from voice_rag.cache.manager import get_cache_manager
from voice_rag.config import get_settings
from voice_rag.tools.execution import execute_tool
from voice_rag.tools.order_status import OrderStatusInput, OrderStatusTool
from voice_rag.tools.registry import ToolRegistry, get_tool_registry
from voice_rag.tools.types import BaseToolInput, ToolResult

_TOOL_QUERIES = [
    "what's the status of order ORD-5001",
    "look up customer account CUST-1001",
    "what's the status of order ORD-5002",
]


def percentile(values: list[float], pct: float) -> float:
    values = sorted(values)
    index = min(len(values) - 1, int(round((pct / 100) * (len(values) - 1))))
    return values[index]


def _print_stats(label: str, durations: list[float], budget_ms: float | None) -> None:
    breach_note = ""
    if budget_ms is not None:
        breaches = sum(1 for d in durations if d > budget_ms)
        breach_note = f" (budget {budget_ms:.0f}ms, breaches {breaches}/{len(durations)})"
    print(f"\n{label} over {len(durations)} calls{breach_note}:")
    print(f"  min    {min(durations):8.4f}ms")
    print(f"  p50    {percentile(durations, 50):8.4f}ms")
    print(f"  p95    {percentile(durations, 95):8.4f}ms")
    print(f"  p99    {percentile(durations, 99):8.4f}ms")
    print(f"  max    {max(durations):8.4f}ms")
    print(f"  mean   {statistics.mean(durations):8.4f}ms")


async def benchmark_tool_node(runs: int) -> None:
    """`tool_node()` end to end, via `LatencyTracker` — fresh session
    per call (so every call is a real execution, never an L1 cache hit,
    the worst-case/representative path) — mirrors
    `scripts/benchmark_router.py`'s `benchmark_router_node`."""
    get_settings.cache_clear()
    get_cache_manager.cache_clear()
    get_tool_registry.cache_clear()
    settings = get_settings()
    budget_ms = settings.latency_budgets.tool_execution_ms
    durations = []
    for i in range(runs):
        query = _TOOL_QUERIES[i % len(_TOOL_QUERIES)]
        result = await tool_node({"session_id": f"bench-{i}", "user_transcript": query})
        durations.append(result["latency_ms"]["tool_execution"])
    _print_stats("tool_node() latency (LatencyTracker, Stage.TOOL_EXECUTION)", durations, budget_ms)


async def benchmark_raw_execute_tool(runs: int) -> None:
    """`execute_tool()` in isolation — no registry selection, no Pydantic
    validation, no L1 cache check, no `LatencyTracker` overhead. The gap
    between this and `tool_node()`'s own number above is what the node
    itself costs."""
    settings = get_settings()
    tool = OrderStatusTool(simulated_latency_seconds=0.0)
    tool_input = OrderStatusInput(order_id="ORD-5001")
    durations = []
    for _ in range(runs):
        start = time.perf_counter()
        await execute_tool(
            tool,
            tool_input,
            timeout_seconds=settings.tool_timeout_seconds,
            max_retries=settings.tool_max_retries,
            backoff_base_seconds=settings.tool_retry_backoff_seconds,
        )
        durations.append((time.perf_counter() - start) * 1000)
    _print_stats("execute_tool() raw latency (no graph/node overhead)", durations, None)


async def benchmark_timeout_enforcement(runs: int) -> None:
    """A tool that never responds, measured through the *full* graph
    (not just `execute_tool()` in isolation, which
    `tests/unit/tools/test_execution.py` already covers precisely) --
    proves the strict-timeout requirement holds under realistic node
    overhead (registry lookup, tracker setup, logging)."""

    class _HangingInput(BaseToolInput):
        order_id: str = "ORD-5001"

    class _HangingTool:
        name = "order_status"
        input_model = _HangingInput
        trigger_keywords = frozenset({"order", "status"})

        def extract_arguments(self, query: str) -> dict:
            return {}

        async def run(self, tool_input) -> ToolResult:
            await asyncio.sleep(30.0)
            raise AssertionError("should have been cancelled by the timeout")

        def render(self, result: ToolResult) -> str:
            return "unreachable"

    registry = ToolRegistry()
    registry.register(_HangingTool())

    original_get_tool_registry = graph_module.get_tool_registry
    graph_module.get_tool_registry = lambda: registry
    try:
        durations = []
        for i in range(min(runs, 20)):  # each call legitimately takes ~timeout ms; keep this short
            get_cache_manager.cache_clear()
            start = time.perf_counter()
            await tool_node({"session_id": f"hang-{i}", "user_transcript": "order status"})
            durations.append((time.perf_counter() - start) * 1000)
        _print_stats(
            "tool_node() latency with a hanging tool (proves the timeout actually cuts it off)",
            durations,
            None,
        )
    finally:
        graph_module.get_tool_registry = original_get_tool_registry


async def benchmark_full_turn_vs_fast(runs: int) -> None:
    """The end-to-end payoff/cost comparison: full graph invocation,
    TOOL route vs. FAST route (the cheapest route, ADR 0006) -- what
    routing to and executing a real (mock) tool actually costs above the
    router's own near-zero overhead."""
    get_settings.cache_clear()
    get_cache_manager.cache_clear()
    get_tool_registry.cache_clear()
    graph = compile_graph()

    print("\nFull turn latency, TOOL route vs. FAST route:")
    for label, query_fn in [
        ("fast", lambda i: "hello there"),
        ("tool (order_status)", lambda i: f"what's the status of order ORD-500{1 + i % 3}"),
    ]:
        durations = []
        for i in range(runs):
            start = time.perf_counter()
            await graph.ainvoke({"session_id": f"turn-{label}-{i}", "user_transcript": query_fn(i)})
            durations.append((time.perf_counter() - start) * 1000)
        print(
            f"  {label:22s} p50={percentile(durations, 50):7.3f}ms  "
            f"mean={statistics.mean(durations):7.3f}ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=200)
    args = parser.parse_args()

    asyncio.run(benchmark_tool_node(args.runs))
    asyncio.run(benchmark_raw_execute_tool(args.runs))
    asyncio.run(benchmark_timeout_enforcement(args.runs))
    asyncio.run(benchmark_full_turn_vs_fast(min(args.runs, 100)))


if __name__ == "__main__":
    main()
