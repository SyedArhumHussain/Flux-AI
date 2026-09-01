#!/usr/bin/env python
"""Retrieval evaluation: dense vs. sparse (BM25) vs. hybrid (RRF) vs.
hybrid+reranked (lexical second-stage rescoring).

Measures Hit Rate@k, MRR@k, and latency for all four retrieval methods
over the labeled eval corpus in `tests/fixtures/rag_eval/` (12 documents,
24 queries — half "keyword" queries that reuse an exact term from the
source document, half "semantic" paraphrases that don't), and prints
before/after comparisons (dense -> hybrid, hybrid -> reranked).

This script does not assert hybrid or reranking is better — it reports
what the numbers say. See `docs/adr/0002-hybrid-rrf-retrieval.md` and
`docs/adr/0003-lexical-reranking.md` for the methodology and the runs
recorded when those decisions were made.

Usage:
    python scripts/evaluate_retrieval.py
    python scripts/evaluate_retrieval.py --top-k 3
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tests" / "fixtures" / "rag_eval"))

from queries import EVAL_CORPUS_DIR, EVAL_QUERIES  # noqa: E402

from voice_rag.rag.pipeline import RagPipeline  # noqa: E402
from voice_rag.rag.types import RetrievedChunk  # noqa: E402


@dataclass
class MethodRun:
    name: str
    reciprocal_ranks: list[float] = field(default_factory=list)
    hits: list[bool] = field(default_factory=list)
    durations_ms: list[float] = field(default_factory=list)
    reciprocal_ranks_by_category: dict[str, list[float]] = field(
        default_factory=lambda: {"keyword": [], "semantic": []}
    )
    hits_by_category: dict[str, list[bool]] = field(
        default_factory=lambda: {"keyword": [], "semantic": []}
    )

    def record(
        self,
        category: str,
        results: list[RetrievedChunk],
        relevant: set[str],
        duration_ms: float,
    ) -> None:
        self.durations_ms.append(duration_ms)
        rank = None
        for i, r in enumerate(results, start=1):
            if Path(r.source).name in relevant:
                rank = i
                break
        rr = 1.0 / rank if rank else 0.0
        hit = rank is not None
        self.reciprocal_ranks.append(rr)
        self.hits.append(hit)
        self.reciprocal_ranks_by_category[category].append(rr)
        self.hits_by_category[category].append(hit)

    def hit_rate(self, subset: list[bool] | None = None) -> float:
        values = subset if subset is not None else self.hits
        return sum(values) / len(values) if values else 0.0

    def mrr(self, subset: list[float] | None = None) -> float:
        values = subset if subset is not None else self.reciprocal_ranks
        return sum(values) / len(values) if values else 0.0

    def latency_percentile(self, pct: float) -> float:
        values = sorted(self.durations_ms)
        if not values:
            return 0.0
        index = min(len(values) - 1, int(round((pct / 100) * (len(values) - 1))))
        return values[index]


_DOC_EXTENSIONS = {".md", ".txt", ".html", ".htm", ".pdf"}


def run_eval(top_k: int) -> dict[str, MethodRun]:
    doc_paths = sorted(p for p in EVAL_CORPUS_DIR.iterdir() if p.suffix.lower() in _DOC_EXTENSIONS)

    pipeline = RagPipeline()
    report = pipeline.ingest(doc_paths)
    n_keyword = sum(1 for q in EVAL_QUERIES if q["category"] == "keyword")
    n_semantic = sum(1 for q in EVAL_QUERIES if q["category"] == "semantic")
    print(
        f"Corpus: {report.documents_ingested} documents -> {report.chunks_created} "
        f"chunks ({report.embedding_dimension}-dim local embeddings)\n"
        f"Queries: {len(EVAL_QUERIES)} ({n_keyword} keyword, {n_semantic} semantic)\n"
        f"top_k = {top_k}\n"
    )

    methods: dict[str, Callable[..., list[RetrievedChunk]]] = {
        "dense": pipeline.retrieve,
        "sparse": pipeline.retrieve_sparse,
        "hybrid": pipeline.retrieve_hybrid,
        "reranked": pipeline.retrieve_reranked,
    }
    runs = {name: MethodRun(name=name) for name in methods}

    for q in EVAL_QUERIES:
        relevant = set(q["relevant_sources"])
        for name, fn in methods.items():
            start = time.perf_counter()
            results = fn(q["query"], top_k=top_k)
            duration_ms = (time.perf_counter() - start) * 1000
            runs[name].record(q["category"], results, relevant, duration_ms)

    return runs


def _print_before_after(
    baseline: MethodRun, candidate: MethodRun, baseline_name: str, candidate_name: str, top_k: int
) -> None:
    hit_delta = candidate.hit_rate() - baseline.hit_rate()
    mrr_delta = candidate.mrr() - baseline.mrr()
    baseline_p50 = baseline.latency_percentile(50)
    candidate_p50 = candidate.latency_percentile(50)
    latency_delta = candidate_p50 - baseline_p50
    print(
        f"  Hit Rate@{top_k}: {baseline.hit_rate():.3f} -> "
        f"{candidate.hit_rate():.3f} ({hit_delta:+.3f})"
    )
    print(f"  MRR@{top_k}:      {baseline.mrr():.3f} -> {candidate.mrr():.3f} ({mrr_delta:+.3f})")
    print(f"  p50 latency:  {baseline_p50:.3f}ms -> {candidate_p50:.3f}ms ({latency_delta:+.3f}ms)")

    # Deliberately conservative: only call it a win if *neither* metric
    # regressed and at least one improved. A metric moving in each
    # direction is reported as "mixed", not rounded up to a win — see
    # docs/adr/0002-hybrid-rrf-retrieval.md ("do not claim Hybrid RAG is
    # better unless the evaluation supports the claim").
    if hit_delta >= 0 and mrr_delta >= 0 and (hit_delta > 0 or mrr_delta > 0):
        print(
            f"  {candidate_name} outperforms {baseline_name} on this eval set "
            f"(Hit Rate {hit_delta:+.3f}, MRR {mrr_delta:+.3f})."
        )
    elif hit_delta == 0 and mrr_delta == 0:
        print(f"  {candidate_name} performed identically to {baseline_name} on this eval set.")
    elif hit_delta <= 0 and mrr_delta <= 0 and (hit_delta < 0 or mrr_delta < 0):
        print(
            f"  {candidate_name} did NOT outperform {baseline_name} on this eval set "
            f"(Hit Rate {hit_delta:+.3f}, MRR {mrr_delta:+.3f}) — do not claim otherwise."
        )
    else:
        print(
            "  Mixed result: Hit Rate and MRR moved in opposite directions "
            f"(Hit Rate {hit_delta:+.3f}, MRR {mrr_delta:+.3f}) — not a clear win or "
            f"loss for {candidate_name} vs. {baseline_name} on this eval set."
        )


def print_report(runs: dict[str, MethodRun], top_k: int) -> None:
    header = (
        f"{'method':8s} {'HitRate@' + str(top_k):>12s} {'MRR@' + str(top_k):>10s} "
        f"{'p50 ms':>10s} {'p95 ms':>10s} {'mean ms':>10s}"
    )
    print(header)
    print("-" * len(header))
    for name, run in runs.items():
        print(
            f"{name:8s} {run.hit_rate():12.3f} {run.mrr():10.3f} "
            f"{run.latency_percentile(50):10.3f} {run.latency_percentile(95):10.3f} "
            f"{statistics.mean(run.durations_ms):10.3f}"
        )

    print("\nBy query category:")
    cat_header = f"{'method':8s} {'category':10s} {'HitRate':>10s} {'MRR':>8s} {'n':>4s}"
    print(cat_header)
    print("-" * len(cat_header))
    for name, run in runs.items():
        for category in ("keyword", "semantic"):
            hits = run.hits_by_category[category]
            rrs = run.reciprocal_ranks_by_category[category]
            print(
                f"{name:8s} {category:10s} {run.hit_rate(hits):10.3f} "
                f"{run.mrr(rrs):8.3f} {len(hits):4d}"
            )

    print("\nBefore/after (dense baseline vs. hybrid):")
    _print_before_after(runs["dense"], runs["hybrid"], "dense", "hybrid", top_k)

    print("\nBefore/after (hybrid baseline vs. reranked):")
    _print_before_after(runs["hybrid"], runs["reranked"], "hybrid", "reranked", top_k)

    dense, hybrid, reranked = runs["dense"], runs["hybrid"], runs["reranked"]
    for category in ("keyword", "semantic"):
        vals = {name: run.hit_rate(run.hits_by_category[category]) for name, run in runs.items()}
        print(
            f"  {category.capitalize()}-query Hit Rate: "
            + " ".join(f"{name}={val:.3f}" for name, val in vals.items())
        )
    print(
        "  MRR@{k}: dense={d:.3f} sparse={s:.3f} hybrid={h:.3f} reranked={r:.3f}".format(
            k=top_k,
            d=dense.mrr(),
            s=runs["sparse"].mrr(),
            h=hybrid.mrr(),
            r=reranked.mrr(),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    runs = run_eval(top_k=args.top_k)
    print_report(runs, top_k=args.top_k)


if __name__ == "__main__":
    main()
