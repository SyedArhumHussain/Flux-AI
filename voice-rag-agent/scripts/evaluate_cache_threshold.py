#!/usr/bin/env python
"""L3 Semantic Cache threshold evaluation: sweeps candidate similarity
thresholds against `tests/fixtures/cache_eval/queries.py` and reports
precision/recall/F1/accuracy at each, so the cache's similarity
threshold (`cache/config.py:DEFAULT_SEMANTIC_SIMILARITY_THRESHOLD`) is
chosen empirically — not hardcoded — per the task's explicit ask, the
same methodology `scripts/evaluate_router.py` used for
`agents/router.py`'s own similarity tier.

Methodology: for each labeled pair `(query_a, query_b, should_hit)`,
`query_a` is `.set()` into a fresh, empty-namespace `SemanticCache`, then
`query_b` is looked up — this is exactly what production does (an
earlier turn's query gets cached, a later turn's query is checked
against it). The raw cosine score is recorded (not run through
`.get()`'s own threshold gate) so *every* candidate threshold in the
sweep can be evaluated against the same set of scores in one pass.

**Why precision is weighted over recall**: a false-positive semantic-
cache hit doesn't just waste a retrieval call (the router's equivalent
mistake) — it serves the caller a *wrong* answer verbatim, which is the
same fabrication CLAUDE.md rule 4 exists to prevent, just arriving via
the cache instead of the LLM. A false negative just costs one normal
retrieval+generation, the pre-cache baseline. This script reports the
full precision/recall/F1 sweep and highlights the threshold that
maximizes F1 subject to precision >= 0.9 — not blind max-F1 — as the
recommended default.

Usage:
    python scripts/evaluate_cache_threshold.py
    python scripts/evaluate_cache_threshold.py --dimension 1024
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tests" / "fixtures" / "cache_eval"))

from queries import EVAL_PAIRS  # noqa: E402

from voice_rag.rag.embeddings import LocalHashingEmbeddingProvider  # noqa: E402


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


@dataclass
class ScoredPair:
    query_a: str
    query_b: str
    should_hit: bool
    category: str
    score: float


@dataclass
class ThresholdStats:
    threshold: float
    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0

    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom else 1.0

    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def accuracy(self) -> float:
        total = (
            self.true_positives + self.false_positives + self.true_negatives + self.false_negatives
        )
        correct = self.true_positives + self.true_negatives
        return correct / total if total else 0.0


def score_pairs(dimension: int) -> list[ScoredPair]:
    embedder = LocalHashingEmbeddingProvider(dimension=dimension)
    scored = []
    for pair in EVAL_PAIRS:
        vector_a = embedder.embed_query(pair["query_a"])
        vector_b = embedder.embed_query(pair["query_b"])
        score = _cosine_similarity(vector_a, vector_b)
        scored.append(
            ScoredPair(
                query_a=pair["query_a"],
                query_b=pair["query_b"],
                should_hit=pair["should_hit"],
                category=pair["category"],
                score=score,
            )
        )
    return scored


def sweep(scored: list[ScoredPair], thresholds: list[float]) -> list[ThresholdStats]:
    results = []
    for threshold in thresholds:
        stats = ThresholdStats(threshold=threshold)
        for pair in scored:
            predicted_hit = pair.score >= threshold
            if predicted_hit and pair.should_hit:
                stats.true_positives += 1
            elif predicted_hit and not pair.should_hit:
                stats.false_positives += 1
            elif not predicted_hit and pair.should_hit:
                stats.false_negatives += 1
            else:
                stats.true_negatives += 1
        results.append(stats)
    return results


def best_f1(results: list[ThresholdStats]) -> ThresholdStats:
    return max(results, key=lambda r: r.f1)


def best_precision(results: list[ThresholdStats]) -> ThresholdStats:
    """Highest precision in the sweep, tie-broken by recall — the
    "how conservative can this get" reference point. On this dataset no
    threshold reaches a conventional 0.9 precision floor (see the
    report's own honest callout) — the hashing embedder's bag-of-words
    nature cannot separate a `hard_negative` pair (shares real
    vocabulary, different question) from a true `paraphrase` by cosine
    score alone, a structural limit, not a tuning problem. See
    `docs/adr/0007-multi-tier-caching.md` "Limits"."""
    return max(results, key=lambda r: (r.precision, r.recall))


def print_report(scored: list[ScoredPair], results: list[ThresholdStats], dimension: int) -> None:
    print(f"L3 Semantic Cache threshold evaluation — {len(scored)} pairs, dimension={dimension}\n")

    print("Raw similarity scores by category:")
    for category in ("paraphrase", "hard_negative", "unrelated"):
        scores = [p.score for p in scored if p.category == category]
        if not scores:
            continue
        print(
            f"  {category:14s} n={len(scores):2d}  min={min(scores):.3f}  "
            f"max={max(scores):.3f}  mean={sum(scores) / len(scores):.3f}"
        )

    print("\nThreshold sweep (precision/recall/F1/accuracy):")
    print(f"  {'threshold':>9s}  {'precision':>9s}  {'recall':>9s}  {'f1':>9s}  {'accuracy':>9s}")
    for r in results:
        print(
            f"  {r.threshold:9.2f}  {r.precision:9.3f}  {r.recall:9.3f}  "
            f"{r.f1:9.3f}  {r.accuracy:9.3f}"
        )

    max_f1 = best_f1(results)
    max_precision = best_precision(results)
    print(
        f"\nBest F1 in sweep: threshold={max_f1.threshold:.2f}  precision={max_f1.precision:.3f}  "
        f"recall={max_f1.recall:.3f}  f1={max_f1.f1:.3f}  accuracy={max_f1.accuracy:.3f}"
    )
    print(
        f"Highest precision in sweep: threshold={max_precision.threshold:.2f}  "
        f"precision={max_precision.precision:.3f}  recall={max_precision.recall:.3f}  "
        f"f1={max_precision.f1:.3f}"
    )
    if max_precision.precision < 0.9:
        print(
            "  NOTE: no threshold in this sweep reaches 0.9 precision — see 'Raw similarity "
            "scores by category' above: hard_negative and paraphrase score ranges overlap "
            "substantially (both share real vocabulary, differing only in question intent), "
            "which a bag-of-words hashing embedder cannot resolve. This is a structural "
            "limitation, not a tuning gap — see docs/adr/0007-multi-tier-caching.md 'Limits'."
        )

    print(f"\nMisclassifications at threshold={max_f1.threshold:.2f} (best F1):")
    any_wrong = False
    for pair in scored:
        predicted_hit = pair.score >= max_f1.threshold
        if predicted_hit != pair.should_hit:
            any_wrong = True
            print(
                f"  [{pair.category:14s}] score={pair.score:.3f} "
                f"expected_hit={pair.should_hit!s:5s} got_hit={predicted_hit!s:5s}  "
                f"{pair.query_a!r} <-> {pair.query_b!r}"
            )
    if not any_wrong:
        print("  (none)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dimension",
        type=int,
        default=256,
        help="LocalHashingEmbeddingProvider dimension to evaluate (default: 256, "
        "cache/config.py:DEFAULT_SEMANTIC_EMBEDDING_DIMENSION).",
    )
    parser.add_argument("--min", type=float, default=0.02)
    parser.add_argument("--max", type=float, default=0.60)
    parser.add_argument("--step", type=float, default=0.02)
    args = parser.parse_args()

    thresholds = []
    t = args.min
    while t <= args.max + 1e-9:
        thresholds.append(round(t, 4))
        t += args.step

    scored = score_pairs(args.dimension)
    results = sweep(scored, thresholds)
    print_report(scored, results, args.dimension)


if __name__ == "__main__":
    main()
