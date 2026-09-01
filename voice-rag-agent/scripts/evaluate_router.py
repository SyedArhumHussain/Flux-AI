#!/usr/bin/env python
"""Fast Router evaluation: accuracy, confusion matrix, false-RAG rate,
false-TOOL rate, and latency, over `tests/fixtures/router_eval/`.

Measures `agents/router.py:route_query()` against the labeled eval set
(80 utterances, 20 per route, three categories — see
`tests/fixtures/router_eval/queries.py`), and reports:

- Overall and per-category, per-route accuracy.
- A full 4x4 confusion matrix (predicted vs. expected).
- **False RAG rate**: of everything NOT labeled RAG, what fraction got
  routed to RAG anyway — the router's job includes *preventing*
  unnecessary retrieval, so this is a direct measure of that failure
  mode (CLAUDE.md/this task: "prevent unnecessary RAG and tool
  execution").
- **False TOOL rate**: same, for TOOL — arguably the more expensive
  mistake to get wrong, since TOOL implies (once real tool-calling
  exists) an external side-effecting operation, not just a wasted
  retrieval call.
- Latency (min/p50/p95/p99/mean) via direct wall-clock timing of
  `route_query()` itself — see `scripts/benchmark_router.py` for the
  `LatencyTracker`-based measurement of the full `router_node` as it
  actually runs inside the graph.

This script does not assert the router is "good enough" — it reports
what the numbers say. See `docs/adr/0006-fast-router.md` for the
methodology and the run recorded when that decision was made.

Usage:
    python scripts/evaluate_router.py
"""

from __future__ import annotations

import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tests" / "fixtures" / "router_eval"))

from queries import EVAL_QUERIES  # noqa: E402

from voice_rag.agents.router import Route, route_query  # noqa: E402

_ROUTES = [r.value for r in Route]


@dataclass
class EvalResult:
    correct: list[bool] = field(default_factory=list)
    correct_by_category: dict[str, list[bool]] = field(
        default_factory=lambda: {"canonical": [], "novel_phrasing": [], "edge_case": []}
    )
    correct_by_route: dict[str, list[bool]] = field(
        default_factory=lambda: {r: [] for r in _ROUTES}
    )
    confusion: Counter = field(default_factory=Counter)  # (expected, predicted) -> count
    predictions: list[tuple[str, str]] = field(default_factory=list)  # (expected, predicted)
    records: list[tuple[str, str, str, str]] = field(default_factory=list)  # query, exp, pred, cat
    durations_ms: list[float] = field(default_factory=list)
    methods: Counter = field(default_factory=Counter)  # "heuristic" | "similarity"

    def accuracy(self, subset: list[bool] | None = None) -> float:
        values = subset if subset is not None else self.correct
        return sum(values) / len(values) if values else 0.0

    def latency_percentile(self, pct: float) -> float:
        values = sorted(self.durations_ms)
        if not values:
            return 0.0
        index = min(len(values) - 1, int(round((pct / 100) * (len(values) - 1))))
        return values[index]

    def false_route_rate(self, route: str) -> float:
        """Of everything NOT labeled `route`, what fraction got routed to
        `route` anyway."""
        not_this_route = [(e, p) for e, p in self.predictions if e != route]
        if not not_this_route:
            return 0.0
        false_positives = sum(1 for _, p in not_this_route if p == route)
        return false_positives / len(not_this_route)


def run_eval() -> EvalResult:
    result = EvalResult()
    for q in EVAL_QUERIES:
        start = time.perf_counter()
        decision = route_query(q["query"])
        duration_ms = (time.perf_counter() - start) * 1000

        predicted = decision.route.value
        expected = q["expected_route"]
        is_correct = predicted == expected

        result.durations_ms.append(duration_ms)
        result.correct.append(is_correct)
        result.correct_by_category[q["category"]].append(is_correct)
        result.correct_by_route[expected].append(is_correct)
        result.confusion[(expected, predicted)] += 1
        result.predictions.append((expected, predicted))
        result.records.append((q["query"], expected, predicted, q["category"]))
        result.methods[decision.method] += 1
    return result


def print_report(result: EvalResult) -> None:
    print(f"Fast Router evaluation — {len(result.correct)} queries\n")

    print(f"Overall accuracy: {result.accuracy():.3f}")
    print(
        f"Classification method used: "
        f"{dict(result.methods)} "
        f"({result.methods['heuristic'] / len(result.correct):.0%} resolved by heuristics alone)"
    )

    print("\nAccuracy by category:")
    for category, values in result.correct_by_category.items():
        print(f"  {category:16s} {result.accuracy(values):.3f}  (n={len(values)})")

    print("\nAccuracy by expected route:")
    for route, values in result.correct_by_route.items():
        print(f"  {route:10s} {result.accuracy(values):.3f}  (n={len(values)})")

    print("\nConfusion matrix (rows=expected, cols=predicted):")
    header = "expected \\ predicted".ljust(22) + "".join(f"{r:>10s}" for r in _ROUTES)
    print(header)
    for expected in _ROUTES:
        row = [str(result.confusion.get((expected, predicted), 0)) for predicted in _ROUTES]
        print(expected.ljust(22) + "".join(f"{v:>10s}" for v in row))

    print("\nFalse route rates (the task's explicit asks):")
    print(
        f"  False RAG rate:  {result.false_route_rate('rag'):.3f}  "
        "(non-RAG queries incorrectly routed to RAG — wasted retrieval, not a wrong answer;"
        " generate_node's own grounding refusal still catches it)"
    )
    print(
        f"  False TOOL rate: {result.false_route_rate('tool'):.3f}  "
        "(non-TOOL queries incorrectly routed to TOOL — the costlier mistake once real"
        " tool-calling exists)"
    )

    print(
        f"\nLatency (route_query() only, no graph overhead) over {len(result.durations_ms)} calls:"
    )
    print(f"  min    {min(result.durations_ms):7.4f}ms")
    print(f"  p50    {result.latency_percentile(50):7.4f}ms")
    print(f"  p95    {result.latency_percentile(95):7.4f}ms")
    print(f"  p99    {result.latency_percentile(99):7.4f}ms")
    print(f"  max    {max(result.durations_ms):7.4f}ms")
    print(f"  mean   {statistics.mean(result.durations_ms):7.4f}ms")

    print("\nMisclassified queries:")
    misclassified = [
        (query, expected, predicted, category)
        for query, expected, predicted, category in result.records
        if predicted != expected
    ]
    if not misclassified:
        print("  (none)")
    else:
        for query, expected, predicted, category in misclassified:
            print(f"  [{category:14s}] {query!r:55s} expected={expected:9s} got={predicted}")


def main() -> None:
    result = run_eval()
    print_report(result)


if __name__ == "__main__":
    main()
