#!/usr/bin/env python
"""LLM time-to-first-token (TTFT) benchmark for `generate_node`.

Measures the **harness overhead** of `agents/graph.py:generate_node` —
prompt construction, `LatencyTracker` bookkeeping, node/async dispatch —
against the 150ms `llm_ttft` budget (`configs/latency_budgets.yaml`,
CLAUDE.md rule 1), using a zero-delay fake `StreamingLLMProvider` in
place of a real network call.

This is **not** a real-provider benchmark. No `ANTHROPIC_API_KEY`/
`OPENAI_API_KEY` was available in the environment this script was written
in, so the actual network+model round-trip time is unmeasured here — see
`docs/adr/0005-streaming-llm-generation.md` ("Limits"). Reporting a
plausible-looking network number without a real call would itself be the
exact kind of fabrication CLAUDE.md rule 4 forbids the *agent* from doing
— this script doesn't do that either. What it measures honestly:

1. How much of the 150ms budget this project's own code consumes before
   any provider network time (`--simulated-network-ms 0`, the default).
2. Given an assumed real network+model latency (`--simulated-network-ms
   N`, e.g. a published benchmark figure for the configured model), the
   resulting total TTFT and how much budget headroom would remain.

Usage:
    python scripts/benchmark_llm.py
    python scripts/benchmark_llm.py --runs 200 --simulated-network-ms 300
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
from collections.abc import AsyncIterator

from voice_rag.agents.graph import generate_node
from voice_rag.config import get_settings


class _FixedDelayFakeProvider:
    """A `StreamingLLMProvider` that waits `delay_s` before its first
    token, then yields the rest immediately — a stand-in for "provider
    network+model time" without a real API key. `delay_s=0` isolates pure
    harness overhead."""

    def __init__(self, delay_s: float, tokens: list[str]):
        self.delay_s = delay_s
        self.tokens = tokens

    async def stream(self, system: str, user: str) -> AsyncIterator[str]:
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        for token in self.tokens:
            yield token


def percentile(values: list[float], pct: float) -> float:
    values = sorted(values)
    index = min(len(values) - 1, int(round((pct / 100) * (len(values) - 1))))
    return values[index]


async def main_async(runs: int, simulated_network_ms: float) -> None:
    from voice_rag.agents import graph as graph_module

    chunks = [{"text": "Our return window is 30 days.", "source": "returns.md", "score": 0.9}]
    state = {"user_transcript": "What is your return policy?", "retrieved_chunks": chunks}

    durations: list[float] = []
    original_get_provider = graph_module.get_llm_provider
    fake = _FixedDelayFakeProvider(simulated_network_ms / 1000, ["Thirty ", "days."])
    graph_module.get_llm_provider = lambda: fake
    try:
        for _ in range(runs):
            result = await generate_node(state)
            durations.append(result["latency_ms"]["llm_ttft"])
    finally:
        graph_module.get_llm_provider = original_get_provider

    budget_ms = get_settings().latency_budgets.llm_ttft_ms
    breaches = sum(1 for d in durations if d > budget_ms)

    label = (
        "harness overhead only (no simulated network time)"
        if simulated_network_ms == 0
        else f"harness overhead + {simulated_network_ms:.0f}ms simulated network/model time"
    )
    print(f"generate_node TTFT over {len(durations)} calls — {label} (budget: {budget_ms}ms):")
    print(f"  min    {min(durations):7.3f}ms")
    print(f"  p50    {percentile(durations, 50):7.3f}ms")
    print(f"  p95    {percentile(durations, 95):7.3f}ms")
    print(f"  p99    {percentile(durations, 99):7.3f}ms")
    print(f"  max    {max(durations):7.3f}ms")
    print(f"  mean   {statistics.mean(durations):7.3f}ms")
    print(f"  budget breaches: {breaches}/{len(durations)}")
    if simulated_network_ms == 0:
        print(
            "\nNo real provider was called — this number excludes actual network+model "
            "latency entirely. It's the ceiling the real provider call must stay under: "
            f"budget_ms - p50_harness_ms ≈ {budget_ms - percentile(durations, 50):.0f}ms of "
            "headroom for the real network round-trip, unverified without a real API key."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument(
        "--simulated-network-ms",
        type=float,
        default=0,
        help="Artificial delay added before the first token, standing in for a real "
        "provider's network+model time (no real call is made either way).",
    )
    args = parser.parse_args()
    asyncio.run(main_async(args.runs, args.simulated_network_ms))


if __name__ == "__main__":
    main()
