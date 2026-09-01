"""Lexical reranking: a cheap second-stage re-scoring pass over an
already-retrieved candidate pool.

## Why reranking, and why *this* reranking

`docs/adr/0002-hybrid-rrf-retrieval.md`'s evaluation left a specific,
reproducible gap: Hit Rate@5 is already high (dense 1.000, hybrid 0.958)
but MRR@5 is not (dense 0.838, hybrid 0.842) — the relevant chunk is
almost always *somewhere* in the top-k, just not reliably ranked first.
That is precisely the failure mode reranking exists for: retrieval (dense
+ sparse + RRF fusion) is responsible for *recall* — get the right chunk
into a wide-enough candidate pool — and a second, cheap re-scoring pass is
responsible for *precision* — put it first once it's there. Reordering an
already-fetched pool cannot fix a miss (Hit Rate is a ceiling reranking
inherits, not one it can raise); it can only fix ordering (MRR). See
`docs/adr/0003-lexical-reranking.md` for the full before/after evaluation.

## Why lexical, not a cross-encoder

The obvious "real" reranker is a cross-encoder (a small transformer
jointly scoring `(query, passage)` pairs) — but that requires a new heavy
dependency (`torch`/`sentence-transformers`) this repo has deliberately
avoided everywhere else in `rag/` (`LocalHashingEmbeddingProvider` over a
real embedding model, hand-rolled BM25 over `rank-bm25` — see ADR 0001/
0002), and its per-pair latency is model- and hardware-dependent in a way
that's hard to bound against the 120ms retrieval budget (CLAUDE.md rule
1: "any dependency added to the hot path must include a latency
estimate"). `lexical_score()` below is pure Python over text already in
memory — its cost is predictable and, per ADR 0003, small relative to the
budget.

## The signal

Three cheap, additive, purely lexical components computed against a
candidate's own text/metadata — no corpus-wide statistics, so this is not
"BM25 again," it's a second opinion using signal the fused rank score
doesn't look at:

- **`coverage`**: fraction of the query's tokens that appear anywhere in
  the chunk text. Rewards a chunk that actually contains what was asked;
  a fused RRF rank score reflects *relative* rank in each source list,
  not how much of the query the chunk actually covers.
- **`heading_coverage`**: same coverage, computed against the chunk's
  `heading_path` tokens alone (`StructuralChunker` metadata). A heading is
  short and curated, so a query term landing there is stronger evidence
  than the same term once in a long chunk body — weighted higher via
  `rerank_heading_weight`.
- **`phrase_bonus`**: a flat bonus if the tokenized query appears as a
  contiguous subsequence of the tokenized chunk text — catches
  near-verbatim queries that a bag-of-tokens measure can't distinguish
  from a scattered/incidental match.

For queries with no lexical overlap with anything in the pool (the
"semantic" category in `tests/fixtures/rag_eval/queries.py`, deliberately
paraphrased away from the source vocabulary), every candidate scores 0 and
the blend in `rerank()` degrades to the original order — by design, this
reranker doesn't have an opinion when it has no lexical signal, rather
than manufacturing one.
"""

from __future__ import annotations

from typing import Protocol

from voice_rag.rag.config import RagConfig
from voice_rag.rag.filtering import MetadataFilter
from voice_rag.rag.tokenize import tokenize
from voice_rag.rag.types import RetrievedChunk


class _BaseRetriever(Protocol):
    """Structural type for whatever `RerankingRetriever` wraps —
    `HybridRetriever`, `DenseRetriever`, and `SparseRetriever` all already
    share this shape, so any of them (or a future stand-in) works without
    an explicit base class."""

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]: ...

    async def aretrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]: ...


def lexical_score(
    query_tokens: list[str],
    chunk: RetrievedChunk,
    heading_weight: float = 0.5,
    phrase_bonus: float = 0.25,
) -> float:
    """Cheap lexical relevance signal for one `(query, chunk)` pair.

    Pure function of already-in-hand text (no index, no corpus
    statistics) so it's trivially unit-testable in isolation from
    `RerankingRetriever`/`rerank()`. See the module docstring for what
    each component means and why.
    """
    if not query_tokens:
        return 0.0
    query_set = set(query_tokens)

    chunk_tokens = tokenize(chunk.text)
    chunk_token_set = set(chunk_tokens)
    coverage = len(query_set & chunk_token_set) / len(query_set)

    heading_path = chunk.metadata.get("heading_path") or []
    heading_tokens = set(tokenize(" ".join(heading_path)))
    heading_coverage = len(query_set & heading_tokens) / len(query_set) if heading_tokens else 0.0

    phrase = 0.0
    n = len(query_tokens)
    if n and n <= len(chunk_tokens):
        for start in range(len(chunk_tokens) - n + 1):
            if chunk_tokens[start : start + n] == query_tokens:
                phrase = phrase_bonus
                break

    return coverage + heading_weight * heading_coverage + phrase


def _normalize(values: list[float]) -> list[float]:
    """Min-max normalize to `[0, 1]`; a constant list maps to all-1.0 (no
    signal to distinguish candidates, so it shouldn't zero out the blend)."""
    if not values:
        return values
    lo, hi = min(values), max(values)
    if hi == lo:
        return [1.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def rerank(
    query: str,
    candidates: list[RetrievedChunk],
    top_k: int,
    weight: float = 0.5,
    heading_weight: float = 0.5,
    phrase_bonus: float = 0.25,
) -> list[RetrievedChunk]:
    """Re-score and re-sort `candidates` (assumed already ranked
    best-first, e.g. `HybridRetriever`'s fused output), then truncate to
    `top_k`.

    Blends each candidate's original (pool-normalized) rank score with a
    pool-normalized lexical score, `weight` controlling how much the
    lexical signal can move the order (`0.0` = original order preserved
    exactly; `1.0` = lexical score alone decides). Both signals are
    min-max normalized *within this candidate pool* before blending —
    the same reasoning as RRF sidestepping raw dense/BM25 scale
    differences (ADR 0002): a fused RRF score and a `[0, ~1.75]` lexical
    score aren't otherwise comparable numbers.

    Returned chunks keep their original `.method`/`.chunk_id`/etc.;
    `.score` becomes the blended rerank score, and the pre-rerank score
    and lexical components are preserved in `.metadata` for debuggability
    (`pre_rerank_score`, `lexical_score`, `reranked: True`).
    """
    if not candidates or not query.strip():
        return candidates[:top_k]

    query_tokens = tokenize(query)
    original_scores = _normalize([c.score for c in candidates])
    lexical_scores_raw = [
        lexical_score(query_tokens, c, heading_weight=heading_weight, phrase_bonus=phrase_bonus)
        for c in candidates
    ]
    lexical_scores = _normalize(lexical_scores_raw)

    blended: list[RetrievedChunk] = []
    for chunk, orig_norm, lex_norm, lex_raw in zip(
        candidates, original_scores, lexical_scores, lexical_scores_raw, strict=True
    ):
        final_score = (1 - weight) * orig_norm + weight * lex_norm
        blended.append(
            chunk.model_copy(
                update={
                    "score": final_score,
                    "metadata": {
                        **chunk.metadata,
                        "reranked": True,
                        "pre_rerank_score": chunk.score,
                        "lexical_score": lex_raw,
                    },
                }
            )
        )

    blended.sort(key=lambda c: (-c.score, c.chunk_id))
    return blended[:top_k]


class RerankingRetriever:
    """Wraps a base retriever (any object with `retrieve()`/`aretrieve()`
    matching `HybridRetriever`'s signature — duck-typed, same composition
    pattern `HybridRetriever` uses over `DenseRetriever`/`SparseRetriever`)
    and reranks its output before the final `top_k` truncation.

    Asks the base retriever for a pool of `max(top_k, rerank_pool_size)`
    results (wider than the caller's final `top_k`, same rationale as
    `HybridRetriever._candidate_k`: reranking a too-narrow pool can only
    reorder what's already there, so give it enough to work with), then
    reranks and truncates to `top_k`.
    """

    def __init__(self, base: _BaseRetriever, config: RagConfig | None = None):
        self.base = base
        self.config = config if config is not None else RagConfig()

    def _pool_k(self, top_k: int) -> int:
        return max(top_k, self.config.rerank_pool_size)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            return []
        resolved_top_k = top_k if top_k is not None else self.config.top_k
        pool = self.base.retrieve(
            query,
            top_k=self._pool_k(resolved_top_k),
            score_threshold=score_threshold,
            metadata_filter=metadata_filter,
        )
        return rerank(
            query,
            pool,
            top_k=resolved_top_k,
            weight=self.config.rerank_weight,
            heading_weight=self.config.rerank_heading_weight,
            phrase_bonus=self.config.rerank_phrase_bonus,
        )

    async def aretrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            return []
        resolved_top_k = top_k if top_k is not None else self.config.top_k
        pool = await self.base.aretrieve(
            query,
            top_k=self._pool_k(resolved_top_k),
            score_threshold=score_threshold,
            metadata_filter=metadata_filter,
        )
        return rerank(
            query,
            pool,
            top_k=resolved_top_k,
            weight=self.config.rerank_weight,
            heading_weight=self.config.rerank_heading_weight,
            phrase_bonus=self.config.rerank_phrase_bonus,
        )
