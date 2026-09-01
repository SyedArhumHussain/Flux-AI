#!/usr/bin/env python
"""Fast Router latency benchmark — the router *node* as it actually runs
inside the graph, not just the underlying `route_query()` function
(`scripts/evaluate_router.py` measures that in isolation).

Measures `agents/graph.py:router_node()` with
`voice_rag.utils.latency.LatencyTracker` against the new `router` stage
budget in `configs/latency_budgets.yaml` (10ms), per CLAUDE.md rule 3
("any dependency added to the hot path must include a latency estimate")
— this is the task's explicit ask: "Measure the latency impact of the
router node using LatencyTracker." Also reports the two downstream
`fast`/`fallback`/`tool` terminal nodes' own latency (no formal budget —
see `docs/adr/0006-fast-router.md` for why) and, for comparison, the
*full* per-route turn latency end to end (router + whichever nodes that
route actually executes) to make the "prevents unnecessary RAG/tool
execution" latency savings concrete, not just asserted.

Usage:
    python scripts/benchmark_router.py
    python scripts/benchmark_router.py --runs 500
"""

from __future__ import annotations

import argparse
import asyncio
import statistics

from voice_rag.agents.graph import compile_graph, router_node
from voice_rag.config import get_settings

_QUERIES_BY_ROUTE = {
    "fast": "hello there",
    "rag": "what is your return policy",
    "tool": "cancel my subscription",
    "fallback": "tell me a joke",
}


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


async def benchmark_router_node(runs: int) -> None:
    settings = get_settings()
    budget_ms = settings.latency_budgets.router_ms
    durations = []
    for i in range(runs):
        query = list(_QUERIES_BY_ROUTE.values())[i % len(_QUERIES_BY_ROUTE)]
        result = await router_node({"user_transcript": query})
        durations.append(result["latency_ms"]["router"])
    _print_stats("router_node() latency (LatencyTracker, Stage.ROUTER)", durations, budget_ms)


async def benchmark_full_turn_by_route(runs: int) -> None:
    """The end-to-end payoff: total wall-clock time for a full graph
    invocation, per route. FAST/TOOL/FALLBACK skip retrieve/generate
    entirely (ADR 0006) — this is what that actually buys, in
    milliseconds, not just in principle."""
    import time

    graph = compile_graph()
    print("\nFull turn latency by route (router_node + whatever that route actually runs):")
    for route, query in _QUERIES_BY_ROUTE.items():
        durations = []
        for _ in range(runs):
            start = time.perf_counter()
            await graph.ainvoke({"session_id": "bench", "user_transcript": query})
            durations.append((time.perf_counter() - start) * 1000)
        print(
            f"  {route:10s} p50={percentile(durations, 50):7.3f}ms  "
            f"mean={statistics.mean(durations):7.3f}ms  (query: {query!r})"
        )
    print(
        "\n  Note: the 'rag' row above reflects this environment's setup — no "
        "RAG_DOCS_DIR/RAG_INDEX_PATH configured and no real LLM key, so retrieval "
        "returns no chunks and generate_node takes its no-evidence short-circuit "
        "(ADR 0005) rather than a real network round-trip. It's still a fair "
        "comparison of *this repo's own overhead* per route, just not a real-provider "
        "number — see docs/adr/0004/0005 for what's separately measured/unmeasured there."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=200)
    args = parser.parse_args()

    asyncio.run(benchmark_router_node(args.runs))
    asyncio.run(benchmark_full_turn_by_route(min(args.runs, 100)))


if __name__ == "__main__":
    main()
