# 0002. Hybrid RAG: dense + BM25 sparse, fused with Reciprocal Rank Fusion

Date: 2026-08-20
Status: accepted

## Context

`docs/adr/0001-standalone-rag-foundation.md` shipped dense-only retrieval
as an explicit, logged gap, with `rag/retriever.py` (the `Retriever`
Protocol `agents/graph.py` will eventually call) reserved untouched for
"Phase 2 hybrid." This work implements that hybrid layer: BM25 sparse
retrieval, concurrent dense+sparse execution, and fusion — still as a
standalone addition to `rag/`, not yet wired into `retriever.py` or
`agents/graph.py` (see "Still out of scope" below).

Two prior artifacts describe hybrid differently than what's built here,
and both deviations are deliberate:

- `docs/development/rag_development.md` / `Settings.rag_hybrid_alpha`
  sketch `final_score = alpha * dense_score + (1 - alpha) * sparse_score`.
- `pyproject.toml`'s `rag` extra had `rank-bm25` declared since Phase 0
  scaffolding, unused until now.

## Decision

### Reciprocal Rank Fusion, not an alpha-weighted blend

Dense cosine similarity (roughly bounded, [0, 1] in practice here) and
BM25 (unbounded, corpus- and query-dependent scale — see the eval numbers
below, where BM25 scores range from under 1 to over 8) are not
comparable numbers. A linear blend needs them normalized first, and the
normalization scheme itself (min-max? per-query softmax? z-score against
what population?) is an extra design decision with no obviously-correct
answer. RRF (`rag/hybrid_retriever.py:reciprocal_rank_fusion`) sidesteps
this: a chunk's fused score is `sum(1 / (k + rank))` over every ranked
list it appears in (`k = 60`, the standard literature default, configurable
via `RagConfig.rrf_k`). It only needs rank order, which dense and sparse
both produce natively. `RAG_HYBRID_ALPHA` / `Settings.rag_hybrid_alpha`
are unaffected by this — they describe a mechanism this implementation
doesn't use; reconcile that when/if `rag/retriever.py` is implemented.

### Hand-rolled BM25, not `rank-bm25`

`rag/sparse_retriever.py:BM25Index` is ~120 lines of standard Okapi BM25
(term frequency, IDF with +1 smoothing, length normalization; `k1`/`b`
configurable via `RagConfig`), with no third-party dependency. Two
reasons, both following the precedent `LocalHashingEmbeddingProvider`
already set in ADR 0001:

1. `tests/unit` stays importable with only `pip install -e ".[dev]"` — no
   `rag` extra needed for the default/tested sparse path either.
2. BM25 is simple enough (unlike, say, a transformer embedding model)
   that hand-rolling it isn't the usual "don't reinvent a library"
   anti-pattern — and it lets dense and sparse share one tokenizer
   (`rag/tokenize.py`, promoted out of `embeddings.py` in this change),
   so "what counts as a token" is consistent between the two retrieval
   paths instead of silently drifting.

`rank-bm25` is removed from `pyproject.toml`'s `rag` extra as dead
weight (see AGENTS.md: don't declare a dependency the code doesn't use).

### Candidate pool wider than the final top_k

`HybridRetriever` asks each method for
`max(top_k * hybrid_candidate_multiplier, hybrid_min_candidate_k)`
candidates (defaults: 4x, floor 20) before fusing, not just `top_k` from
each. A chunk ranked #15 by dense but #1 by sparse should still get a
fair shot at the fused top_k; asking each side for only `top_k` would
silently bias fusion toward whatever the smaller, stricter list already
agreed on.

### Metadata filtering, deduplication, final evidence selection

- `filtering.py:matches_filter` is shared by `LocalVectorStore.search()`
  and `BM25Index.search()` — a dict (exact-match, list-membership for
  `heading_path`) or a callable predicate, applied while scanning
  candidates, before ranking/truncation (filtering after top-k
  truncation can wrongly drop what would've ranked highly within the
  filtered subset).
- `hybrid_retriever.py:deduplicate` removes near-duplicate fused results
  (Jaccard token-set similarity ≥ `RagConfig.dedup_similarity_threshold`,
  default 0.92) in rank order, greedily — catches heavily-overlapping
  adjacent chunks from `FixedSizeChunker`'s overlap windows without
  discarding chunks that merely share vocabulary. Verified in
  `tests/integration/rag/test_hybrid_integration.py` against a
  synthetic heavy-overlap corpus.
- The pipeline (fuse → dedup → threshold → truncate to top_k) *is* the
  final evidence selection — `RagPipeline.retrieve_hybrid()`'s return
  value is what would be handed to the LLM for grounding. No separate
  "evidence selection" step exists because none was needed: every
  `RetrievedChunk` already carries `.source`, never fabricated.

### `RagPipeline` surface: additive, not a replacement

`retrieve()` (dense) keeps its exact Phase 1 signature and behavior —
`metadata_filter` is a new optional parameter, not a breaking change.
`retrieve_sparse()`/`retrieve_hybrid()` (+ `aretrieve_*`) are new,
separate methods. `ingest()` now also feeds `BM25Index`, from the same
`chunks` list already computed for the dense store — dense and sparse can
never drift out of sync from a single `ingest()` call. `RagPipeline.load()`
rebuilds the sparse index from the reloaded store's own chunks (no second
persistence file to keep in sync with the first).

### Still out of scope

`rag/retriever.py` (`Retriever` Protocol, `NotImplementedRetriever`) and
`agents/graph.py`/`AgentState` wiring are untouched, same as ADR 0001 —
this task's requirements didn't ask for that wiring, and touching the
graph risks the "ensure existing dense retrieval remains intact"
constraint for no requested benefit. Reranking is explicitly not added
(per this task's constraint) — only merging dense and sparse.

## Evaluation

`scripts/evaluate_retrieval.py` measures Hit Rate@k and MRR@k over
`tests/fixtures/rag_eval/` (12 topically-distinct documents, 34 chunks,
24 labeled queries — 12 "keyword" queries reusing an exact term/identifier
from their source document, 12 "semantic" paraphrases that don't), local
hashing embeddings (no `OPENAI_API_KEY` in this environment). Full output
reproduced below; the numbers are exact but the eval set is small — see
"Limits" below.

### top_k = 5

| method | Hit Rate@5 | MRR@5 | p50 latency |
|---|---:|---:|---:|
| dense  | 1.000 | 0.838 | 16.3ms |
| sparse | 0.917 | 0.854 | 0.05ms |
| hybrid | 0.958 | 0.842 | 17.3ms |

By category: dense already hits 1.000 on both keyword and semantic at
this k; sparse is weaker on semantic (0.833) as expected; hybrid
(0.917 semantic) partially — not fully — recovers sparse's semantic gap
without matching dense. **Verdict at k=5: mixed.** Hit Rate regresses
slightly (-0.042) relative to dense-only, MRR ticks up marginally
(+0.004). This is not a case for claiming hybrid is better.

### top_k = 3

| method | Hit Rate@3 | MRR@3 | p50 latency |
|---|---:|---:|---:|
| dense  | 0.875 | 0.812 | 16.6ms |
| sparse | 0.917 | 0.854 | 0.05ms |
| hybrid | 0.917 | 0.833 | 17.0ms |

**Verdict at k=3: hybrid wins outright** (Hit Rate +0.042, MRR +0.021,
both non-negative and one strictly positive). The mechanism is visible in
the category breakdown: dense's keyword Hit Rate drops to 0.917 at this
tighter cutoff (misses one exact-term query it only weakly ranked),
sparse recovers it perfectly (1.000), and hybrid inherits sparse's
recovery while keeping dense's semantic performance (0.833, unchanged) —
exactly the failure mode `docs/development/rag_development.md` predicted
dense-only would have with exact terms, reproduced and then fixed by
fusion, at this cutoff.

### Concurrency: measured, and it's a net loss at this scale

`HybridRetriever.aretrieve()` runs dense and sparse via `asyncio.gather`,
as required. Measured over 150 calls against the same 34-chunk corpus:

| path | p50 | p95 |
|---|---:|---:|
| sync (sequential dense then sparse) | 16.9ms | 20.2ms |
| async (`asyncio.gather`) | 32.9ms | 38.4ms |

The concurrent path is ~2x *slower*, not faster. Both `DenseRetriever`
and `SparseRetriever`'s async methods offload to a thread
(`asyncio.to_thread`) so `gather` can run them "in parallel," but the
underlying work here is CPU-bound Python (feature hashing, brute-force
cosine, BM25 term scoring) — thread dispatch/scheduling overhead exceeds
whatever the GIL lets two CPU-bound threads actually overlap. This is a
known, expected characteristic of `asyncio.to_thread` for CPU-bound work,
not a bug. The concurrency requirement is implemented correctly and is
expected to pay off once dense or sparse retrieval involves genuine I/O
(a remote Qdrant call, a remote BM25/Elasticsearch call, or — closer to
this codebase — `OpenAIEmbeddingProvider`'s network call replacing the
local hashing embedder) — but that hasn't been measured, since no
`OPENAI_API_KEY` is available in this environment. **Do not read the
`asyncio.gather` requirement as already having paid off latency-wise; it
hasn't, yet, on this stack.**

### Limits of this evaluation

- 12 documents / 34 chunks is foundation-phase scale, not a production
  corpus — dense already gets a perfect Hit Rate@5 here because 12
  well-separated topics is an easy retrieval problem. A larger, noisier
  corpus with more near-duplicate topics and more exact-ID-style queries
  is where hybrid's advantage over dense-only is expected to be larger
  and more consistent — that's untested here.
- `LocalHashingEmbeddingProvider`, not a real semantic embedding model
  (per ADR 0001) — dense's numbers above are a lower bound on what a real
  embedding model would do, in both directions.
- Retrieval latency stays far inside the 120ms budget at this scale for
  all three methods; that says nothing about `LocalVectorStore`'s already
  -documented O(n·d) scaling ceiling (ADR 0001) once a corpus grows past
  foundation size.

## Consequences

**Easier:**
- Dense, sparse, and hybrid are all independently callable and testable
  (`RagPipeline.retrieve`/`retrieve_sparse`/`retrieve_hybrid`), so future
  work (reranking, real embedding models, a real vector DB) can be
  evaluated against this same eval harness one substitution at a time.
- `rag/tokenize.py` gives dense and sparse one lexical definition instead
  of two that could silently drift.

**Harder / open:**
- The honest headline finding is **"mixed at top_k=5, a clear win at
  top_k=3, on a small eval corpus"** — not "hybrid is better." Anyone
  wiring this into `agents/graph.py` later should re-run
  `scripts/evaluate_retrieval.py` against a larger, real corpus before
  treating hybrid as strictly superior to the dense-only Phase 1 baseline.
- `asyncio.gather` concurrency is currently a latency cost, not a
  benefit, until either retriever does real I/O. Don't hold this up as a
  finished performance win in `PROJECT_STATUS.md`/`CHANGELOG.md`.
- `rag/retriever.py`/`agents/graph.py` wiring, sparse index persistence
  format (currently rebuilt from the dense store's chunks — fine at this
  scale, revisit if that rebuild ever shows up as slow), and a real
  vector DB swap-in are all still open, same as ADR 0001.
