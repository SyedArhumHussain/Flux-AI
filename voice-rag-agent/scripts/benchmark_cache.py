#!/usr/bin/env python
"""Multi-tier cache latency + hit-rate benchmark.

Measures `agents/graph.py:cache_lookup_node()` with
`voice_rag.utils.latency.LatencyTracker` against the `cache_lookup` stage
budget (`configs/latency_budgets.yaml`, 5ms) — the task's explicit "sub-
5ms latency budget" ask — the same way `scripts/benchmark_router.py`
measures `router_node()` against its own budget. Also reports:

- Raw per-tier lookup latency (L1/L2/L3 in isolation, no graph/
  `LatencyTracker` overhead), to show where cache_lookup's time actually
  goes.
- Hit rate under a synthetic mixed workload (exact repeats -> L2, near-
  paraphrases -> L3, genuinely novel queries -> miss) — a plausible
  approximation of real traffic, not a claim about real caller behavior
  (no real call transcripts exist yet — same caveat
  `scripts/evaluate_router.py`'s dataset carries).

Usage:
    python scripts/benchmark_cache.py
    python scripts/benchmark_cache.py --runs 500
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time

from voice_rag.agents.graph import cache_lookup_node
from voice_rag.cache.config import CacheConfig
from voice_rag.cache.manager import CacheManager, build_cache_manager, get_cache_manager
from voice_rag.config import get_settings

# (query, is_exact_repeat_of_a_seed, is_paraphrase_of_a_seed)
_SEED_QUERIES = [
    "What is your return policy?",
    "How do I reset my password?",
    "What are your business hours?",
    "Where is your store located?",
    "How does the warranty work?",
]
_PARAPHRASES = {
    "What is your return policy?": "What's your policy on returns and refunds?",
    "How do I reset my password?": "How can I reset my account password?",
}
_NOVEL_QUERIES = [
    "Can I change my delivery address after ordering?",
    "Do you price match competitors?",
    "What's your policy on lost packages?",
    "Can I get an invoice for my purchase?",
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


def _seed_manager(manager: CacheManager) -> None:
    """Populate L2/L3 with the seed queries' (fake) grounded answers, so
    the benchmark measures real hit-path latency, not just miss-path."""
    for query in _SEED_QUERIES:
        manager.store_response(
            query,
            response_text=f"Answer to: {query}",
            response_is_grounded=True,
            retrieved_chunks=[{"text": "fact", "source": "doc.md", "score": 0.9}],
        )


def benchmark_cache_lookup_node(runs: int) -> None:
    """`cache_lookup_node()` end to end, via `LatencyTracker` — the
    task's explicit ask. Mixes exact repeats (L2 hit), paraphrases (L3
    hit), and novel queries (miss) so the reported latency reflects all
    three lookup paths, not just the cheapest one."""
    get_cache_manager.cache_clear()
    manager = get_cache_manager()
    _seed_manager(manager)

    workload = (
        list(_SEED_QUERIES)  # exact repeats -> L2 hits
        + list(_PARAPHRASES.values())  # paraphrases -> L3 hits (maybe)
        + list(_NOVEL_QUERIES)  # -> misses
    )
    settings = get_settings()
    budget_ms = settings.latency_budgets.cache_lookup_ms
    durations = []
    tiers = {"l2": 0, "l3": 0, "miss": 0}
    for i in range(runs):
        query = workload[i % len(workload)]
        result = cache_lookup_node_sync(query)
        durations.append(result["latency_ms"]["cache_lookup"])
        tiers[result.get("cache_tier") or "miss"] += 1
    _print_stats(
        "cache_lookup_node() latency (LatencyTracker, Stage.CACHE_LOOKUP)", durations, budget_ms
    )
    print(f"\n  Tier breakdown over {runs} calls: {tiers}")
    print(f"  Hit rate: {(tiers['l2'] + tiers['l3']) / runs:.1%}")


def cache_lookup_node_sync(query: str) -> dict:
    # No explicit "namespace" -> cache_lookup_node falls back to
    # Settings.cache_default_namespace, the same namespace _seed_manager()
    # wrote into (also the default) -- matching them is the point here.
    return asyncio.run(cache_lookup_node({"session_id": "bench", "user_transcript": query}))


def benchmark_raw_tiers(runs: int) -> None:
    """Raw per-tier latency, no graph/`LatencyTracker` overhead — shows
    where `cache_lookup_node`'s time actually goes."""
    config = CacheConfig(semantic_max_entries=256, response_max_entries=2000)
    manager = build_cache_manager(config)
    _seed_manager(manager)

    print("\nRaw per-tier lookup latency (no graph overhead):")
    tier_queries = [("L2 exact hit", _SEED_QUERIES[0]), ("L3 hit or miss", "novel query text")]
    for label, query in tier_queries:
        durations = []
        for _ in range(runs):
            start = time.perf_counter()
            manager.lookup_response(query)
            durations.append((time.perf_counter() - start) * 1000)
        _print_stats(f"  {label}", durations, None)


def benchmark_at_scale(entries: int, runs: int) -> None:
    """L3's cost scales with how many entries are in a namespace (brute-
    force scan, same design as `rag/vector_store.py:LocalVectorStore`) —
    this measures lookup latency once the namespace is near its
    `semantic_max_entries` cap, not just against a handful of seeds."""
    config = CacheConfig(semantic_max_entries=entries + 10)
    manager = build_cache_manager(config)
    for i in range(entries):
        manager.store_response(
            f"filler query number {i} about something unrelated",
            response_text="filler answer",
            response_is_grounded=True,
            retrieved_chunks=[],
        )

    durations = []
    for _ in range(runs):
        start = time.perf_counter()
        manager.lookup_response("a brand new query that matches nothing cached")
        durations.append((time.perf_counter() - start) * 1000)
    _print_stats(f"\nL3 scan latency at {entries} entries in the namespace", durations, None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=200)
    args = parser.parse_args()

    benchmark_cache_lookup_node(args.runs)
    benchmark_raw_tiers(min(args.runs, 100))
    benchmark_at_scale(entries=128, runs=min(args.runs, 100))
    benchmark_at_scale(entries=256, runs=min(args.runs, 100))  # 2x the default cap, for headroom


if __name__ == "__main__":
    main()
