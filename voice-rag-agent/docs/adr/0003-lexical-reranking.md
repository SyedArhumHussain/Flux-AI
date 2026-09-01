# 0003. Lexical reranking as a second-stage pass over hybrid retrieval

Date: 2026-08-24
Status: accepted

## Context

`docs/adr/0002-hybrid-rrf-retrieval.md`'s evaluation left a specific,
reproducible gap, re-confirmed by re-running `scripts/evaluate_retrieval.py`
against the unchanged `tests/fixtures/rag_eval/` corpus this session before
touching any code: **Hit Rate is already high** (dense 1.000, hybrid 0.958
at top_k=5) **but MRR is not** (dense 0.838, hybrid 0.842 at top_k=5; dense
0.812, hybrid 0.833 at top_k=3). The relevant chunk is almost always
*somewhere* in the top-k, just not reliably ranked first. Reranking exists
precisely for this failure mode: retrieval (dense + sparse + RRF fusion) is
responsible for *recall*, and a second, cheap re-scoring pass is
responsible for *precision*. `ROADMAP.md` Phase 3 lists this as "Optional
reranking node (only if it fits the retrieval budget, or moved off critical
path)"; ADR 0002 explicitly deferred it ("Reranking is explicitly not
added (per this task's constraint) — only merging dense and sparse").

Two hard constraints from `CLAUDE.md` bound the design:

- **The 120ms retrieval budget is real.** Hybrid retrieval already
  measures ~17ms p50 at this eval corpus's scale (ADR 0002), leaving
  headroom, but any new stage on the hot path needs a measured latency
  estimate, not an assertion.
- **No LLM-blocking strategy.** The task explicitly rules out HyDE-style
  approaches for this reason. The same reasoning excludes a heavy,
  hard-to-bound reranking approach: a neural cross-encoder (a small
  transformer jointly scoring `(query, passage)` pairs — the "obvious"
  reranker) needs a new dependency this repo has deliberately avoided
  everywhere else in `rag/` (`LocalHashingEmbeddingProvider` over a real
  embedding model, hand-rolled BM25 over `rank-bm25` — ADR 0001/0002), and
  its per-pair cost is model- and hardware-dependent in a way that's hard
  to bound confidently against 120ms without first adding and benchmarking
  `torch`/`sentence-transformers`.

## Decision

### Lexical reranking, not a cross-encoder

`rag/reranker.py` implements a purely lexical, dependency-free second-stage
rescoring pass — pure Python over text already in memory, no index, no
corpus statistics, no network call, no new dependency:

- `lexical_score(query_tokens, chunk)`: `coverage` (fraction of query
  tokens present in the chunk text) + `rerank_heading_weight *
  heading_coverage` (same coverage measured against the chunk's
  `heading_path` alone — a curated, short signal `StructuralChunker`
  already produces but nothing previously scored against) +
  `rerank_phrase_bonus` (flat bonus if the query is a contiguous token
  subsequence of the chunk). Same tokenizer (`rag/tokenize.py`) dense and
  sparse already share.
- `rerank(query, candidates, top_k, weight)`: min-max normalizes both the
  candidates' original (fused) score and their lexical score *within the
  pool* before blending (`final = (1-weight)*orig_norm + weight*lex_norm`)
  — the same reasoning ADR 0002 used to justify RRF over a raw alpha
  blend: a fused RRF score and a raw lexical score aren't otherwise
  comparable numbers. For a query with zero lexical overlap anywhere in
  the pool (the eval corpus's "semantic" category, deliberately
  paraphrased away from the source vocabulary), every candidate scores 0
  and the blend degrades to the original order — the reranker has no
  opinion when it has no signal, rather than manufacturing one.
- `RerankingRetriever`: wraps any base retriever exposing
  `retrieve()`/`aretrieve()` (`HybridRetriever`'s own shape — a
  `Protocol`, so no inheritance needed), asks it for
  `max(top_k, rerank_pool_size)` candidates, reranks, truncates to
  `top_k`. Same "ask for more than you'll return" pattern
  `HybridRetriever._candidate_k` already established — reranking a
  too-narrow pool can only reorder what's already there.

**This cannot fix a miss.** Hit Rate is a ceiling reranking inherits from
retrieval, not one it can raise; it can only improve MRR by reordering
what's already in the fetched pool. That's a feature of the design, not a
gap: it's the correct division of labor between the two stages.

### Wired additively, same pattern as ADR 0002

`RagPipeline.retrieve_reranked()` / `aretrieve_reranked()` are new methods
alongside `retrieve()` / `retrieve_hybrid()` — not a default replacement.
`rag/retriever.py` (`Retriever` Protocol) and `agents/graph.py`/
`AgentState` remain untouched, same "still out of scope" as ADR 0001/0002.

### Config

`RagConfig` gains four knobs (all env-overridable, `RAG_RERANK_*`):
`rerank_pool_size` (20, matches `hybrid_min_candidate_k`'s scale),
`rerank_weight` (0.5 — blend weight, `0.0` = no-op), `rerank_heading_weight`
(0.5), `rerank_phrase_bonus` (0.25). These are the defaults evaluated
below; not swept/tuned beyond that (see "Limits").

## Evaluation

`scripts/evaluate_retrieval.py` extended with a fourth method,
`reranked` = `HybridRetriever` (unchanged) → `RerankingRetriever` (new,
default config). Same 12-document / 34-chunk `tests/fixtures/rag_eval/`
corpus, same 24 labeled queries (12 keyword, 12 semantic) as ADR 0002 — the
dense/sparse/hybrid columns below reproduce ADR 0002's numbers (run fresh
this session, before any code change, as the recorded baseline).

### top_k = 5

| method   | Hit Rate@5 | MRR@5 | p50 latency |
|---|---:|---:|---:|
| dense    | 1.000 | 0.838 | 16.5ms |
| sparse   | 0.917 | 0.854 | 0.09ms |
| hybrid   | 0.958 | 0.842 | 17.3ms |
| reranked | 0.958 | **0.862** | 18.9ms |

Hybrid → reranked: **Hit Rate +0.000, MRR +0.021** (0.842 → 0.862) — a
clean win, no recall regression. Reranked's MRR@5 (0.862) now beats every
individual method, including sparse (0.854), while keeping hybrid's
semantic Hit Rate advantage over sparse (0.917 vs. 0.833).

### top_k = 3

| method   | Hit Rate@3 | MRR@3 | p50 latency |
|---|---:|---:|---:|
| dense    | 0.875 | 0.812 | 16.6ms |
| sparse   | 0.917 | 0.854 | 0.09ms |
| hybrid   | 0.917 | 0.833 | 17.2ms |
| reranked | 0.917 | **0.854** | 18.7ms |

Hybrid → reranked: **Hit Rate +0.000, MRR +0.021** (0.833 → 0.854) — the
same clean win at this cutoff, matching sparse's MRR ceiling exactly while
keeping hybrid's Hit Rate.

### By query category (top_k=5) — confirms the mechanism, not just the aggregate

| method   | category | Hit Rate | MRR |
|---|---|---:|---:|
| hybrid   | keyword  | 1.000 | 0.875 |
| reranked | keyword  | 1.000 | **0.917** |
| hybrid   | semantic | 0.917 | 0.808 |
| reranked | semantic | 0.917 | 0.808 |

Exactly the predicted split: **keyword MRR improves** (+0.042 — lexical
coverage/heading/phrase signal has something real to grab onto),
**semantic MRR is unchanged** (+0.000 — no lexical overlap by
construction, so the reranker is a no-op, as designed, not a regression).
This isolates the mechanism: the win is real signal on keyword-style
queries, not noise or an artifact of the blend weight.

### Latency: measured, not estimated

`scripts/benchmark_rag.py --method {dense,hybrid,reranked}`, 200 calls
each, `LatencyTracker` against the 120ms retrieval budget (CLAUDE.md rule
1/3):

| corpus scale | method | p50 | p95 | p99 | mean | breaches |
|---|---|---:|---:|---:|---:|---:|
| 4 docs / 10 chunks | dense | 4.95ms | 5.25ms | 5.60ms | 4.99ms | 0/200 |
| 4 docs / 10 chunks | hybrid | 5.21ms | 5.74ms | 7.03ms | 5.33ms | 0/200 |
| 4 docs / 10 chunks | reranked | 5.50ms | 6.37ms | 7.51ms | 5.65ms | 0/200 |
| 12 docs / 34 chunks | dense | 16.23ms | 17.09ms | 20.07ms | 16.40ms | 0/200 |
| 12 docs / 34 chunks | hybrid | 17.58ms | 18.81ms | 21.64ms | 17.82ms | 0/200 |
| 12 docs / 34 chunks | reranked | 18.13ms | 19.33ms | 21.36ms | 18.30ms | 0/200 |

Reranking adds **~0.3–0.5ms p50** over hybrid at the small corpus and
**~0.5ms p50** at the larger one (17.58ms → 18.13ms) — the extra cost is a
single pass of pure-Python tokenization/scoring over a `rerank_pool_size`
(20) candidate list, not something that scales with corpus size the way
dense/sparse search does. Total reranked p50 at the larger corpus (18.1ms)
uses **~15% of the 120ms retrieval budget**, leaving ~102ms of headroom
for corpus growth and the eventual real vector DB / real embedding model
swap (both still open per ADR 0001/0002). **Zero budget breaches across
1,200 calls (200 × 2 corpus scales × 3 methods).**

## Consequences

**Easier:**
- A clean MRR win (+0.021) at both evaluated cutoffs with **zero** Hit
  Rate regression — the conservative "don't call it a win unless neither
  metric regressed" bar from ADR 0002's own conclusion logic is met, not
  just approached (`scripts/evaluate_retrieval.py`'s before/after
  reporting now runs this same check automatically for hybrid → reranked).
- Zero new dependencies; `lexical_score()`/`rerank()` are pure functions,
  unit-tested in isolation from retrieval (`tests/unit/rag/test_reranker.py`)
  the same way `reciprocal_rank_fusion()`/`deduplicate()` are (ADR 0002).
  `RerankingRetriever` composes over `HybridRetriever` via a `Protocol`,
  so any future retriever with the same shape can be reranked without
  modification.
- Latency overhead is small, measured (not estimated), and doesn't
  meaningfully erode the 120ms budget's headroom at either corpus scale
  tested.

**Harder / open:**
- Same eval-corpus-size caveat as ADR 0002: 12 documents / 34 chunks is
  foundation scale. The keyword-query win here is a real, isolated
  mechanism (lexical coverage/heading/phrase match), so it's expected to
  generalize directionally, but the *magnitude* (+0.021 MRR) is only
  measured at this scale.
- **This reranker cannot help semantic queries, by design** — it has zero
  lexical signal to work with when the query and chunk share no
  vocabulary, so it's a no-op there rather than a win. A semantic
  reranker (e.g. a cross-encoder) could close that remaining MRR gap, but
  was deliberately not built here (see "Decision" — dependency and
  latency-boundedness tradeoff). If a real embedding model
  (`OpenAIEmbeddingProvider`) replaces the local hashing embedder later,
  re-evaluate whether the semantic gap narrows on its own before
  reaching for a cross-encoder.
- `rerank_weight=0.5` (and the heading/phrase weights) are the defaults
  evaluated above, not swept against this eval set or tuned on a larger
  one — revisit before treating 0.5 as anything more than "a reasonable
  starting point that measured well."
- `rag/retriever.py`/`agents/graph.py` wiring is still open, same as ADR
  0001/0002 — `retrieve_reranked()` is available standalone but nothing
  calls it from the graph yet.

## Verdict: kept

Per the task constraint ("keep the implementation only if it provides
meaningful, measurable value without destroying the latency budget"):
**kept**. MRR improves at both evaluated cutoffs (+0.021 / +0.021) with no
Hit Rate regression at either, the mechanism is isolated and explained
(keyword-only improvement, semantic no-op) rather than an unexplained
aggregate delta, and the measured latency cost (~0.5ms p50 over hybrid,
0/200 budget breaches at both corpus scales) is a small fraction of the
120ms retrieval budget.
