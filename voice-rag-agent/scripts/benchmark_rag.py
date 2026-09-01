#!/usr/bin/env python
"""Retrieval latency benchmark for the standalone RAG pipeline.

Measures `RagPipeline.retrieve()` / `retrieve_hybrid()` / `retrieve_reranked()`
(`--method`) with `voice_rag.utils.latency.LatencyTracker` against the
`retrieval` stage budget in `configs/latency_budgets.yaml` (120ms), per
CLAUDE.md rule 3 ("any dependency added to the hot path must include a
latency estimate").

This script lives outside `src/voice_rag/rag/` deliberately: it imports
`voice_rag.config`/`voice_rag.utils.latency` to reuse the app's existing
budget/tracking convention, which the `rag` package itself does not
depend on (see `docs/adr/0001-standalone-rag-foundation.md`).

Usage:
    python scripts/benchmark_rag.py
    python scripts/benchmark_rag.py --docs-dir path/to/docs --runs 200
    python scripts/benchmark_rag.py --method reranked --runs 200
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from voice_rag.config import get_settings
from voice_rag.rag.pipeline import RagPipeline
from voice_rag.utils.latency import LatencyTracker, Stage

DEFAULT_DOCS_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "rag"
DEFAULT_QUERIES = [
    "What is the TTFA latency budget for retrieval?",
    "How does LiveKit handle a caller interrupting the agent?",
    "Why fuse dense and sparse retrieval scores?",
    "What water temperature should I use to brew coffee?",
]


def percentile(values: list[float], pct: float) -> float:
    values = sorted(values)
    index = min(len(values) - 1, int(round((pct / 100) * (len(values) - 1))))
    return values[index]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--method",
        choices=["dense", "hybrid", "reranked"],
        default="dense",
        help="Retrieval method to benchmark (default: dense, the Phase 1 baseline).",
    )
    args = parser.parse_args()

    doc_paths = sorted(args.docs_dir.glob("*"))
    if not doc_paths:
        raise SystemExit(f"no documents found in {args.docs_dir}")

    pipeline = RagPipeline()
    report = pipeline.ingest(doc_paths)
    print(
        f"Ingested {report.documents_ingested} documents -> "
        f"{report.chunks_created} chunks ({report.embedding_dimension}-dim "
        f"local embeddings) in {report.duration_ms:.1f}ms"
    )

    retrieve_fn = {
        "dense": pipeline.retrieve,
        "hybrid": pipeline.retrieve_hybrid,
        "reranked": pipeline.retrieve_reranked,
    }[args.method]

    settings = get_settings()
    tracker = LatencyTracker(budgets=settings.latency_budgets)
    budget_ms = settings.latency_budgets.retrieval_ms

    for i in range(args.runs):
        query = DEFAULT_QUERIES[i % len(DEFAULT_QUERIES)]
        with tracker.measure(Stage.RETRIEVAL):
            retrieve_fn(query, top_k=args.top_k)

    durations = [r.duration_ms for r in tracker.results()]
    breaches = sum(1 for r in tracker.results() if not r.within_budget)

    print(
        f"\nRetrieval latency [{args.method}] over {len(durations)} calls (budget: {budget_ms}ms):"
    )
    print(f"  min    {min(durations):7.3f}ms")
    print(f"  p50    {percentile(durations, 50):7.3f}ms")
    print(f"  p95    {percentile(durations, 95):7.3f}ms")
    print(f"  p99    {percentile(durations, 99):7.3f}ms")
    print(f"  max    {max(durations):7.3f}ms")
    print(f"  mean   {statistics.mean(durations):7.3f}ms")
    print(f"  budget breaches: {breaches}/{len(durations)}")


if __name__ == "__main__":
    main()
