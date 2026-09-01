# 0007. Multi-tier caching: L1 session, L2 exact-match, L3 semantic

Date: 2026-08-25
Status: accepted

## Context

Every RAG-route turn pays the full `cache_lookup`-free cost: hybrid+
reranked retrieval (ADR 0002/0003/0004, ~35.5ms p50 measured) plus a
real LLM call (ADR 0005, budgeted 150ms). Two classes of repeated work
are wasted here:

- **Exact repeats** — the same caller, or a different caller in the same
  tenant, asking the literal same question ("what's your return
  policy") more than once.
- **Semantically equivalent repeats** — the same question, phrased
  differently ("what's your policy on returns?").

Neither needs a fresh retrieval+generation round trip if a prior turn's
answer is still valid. This is not on `ROADMAP.md` as a numbered phase —
the roadmap stops at Phase 6 (Fast Router) with Phase 5 reserved-but-
unscoped. This ADR (and `ROADMAP.md`'s new Phase 7 section) documents
this the same way ADR 0006 pulled Phase 6 forward ahead of Phase 5: a
task-directed request to build ahead of the written sequence, flagged
explicitly rather than silently added.

`configs/latency_budgets.yaml` already anticipated this: its
`breach_action` enum has included `degrade_to_cache` since Phase 0,
unused until now.

## Decision

### Three tiers, cheapest/most-precise first

`src/voice_rag/cache/` — a new top-level package, peer to `rag/`, `llm/`,
`agents/` (per `AGENTS.md`'s placement rule: this has real tunable
config and its own eval-driven threshold, the same category as `rag/`
and `agents/router.py`, not generic infrastructure like `utils/`):

```
cache/
  types.py            # CachedResponse, CacheMetrics, CacheLookupResult
  config.py           # CacheConfig (pydantic, from_env()) -- mirrors rag/config.py:RagConfig
  session_cache.py     # L1
  response_cache.py    # L2
  semantic_cache.py    # L3
  manager.py          # CacheManager -- the seam agents/graph.py calls
```

- **L1 (`session_cache.py`)**: in-memory, per-`(namespace, session_id)`
  recent turns (bounded, `session_max_turns`) and tool outputs (keyed by
  `tool_name:args_key` — nothing writes here yet, since `tool_node`
  (ADR 0006) is still a stub, but the API exists and is tested, the same
  "component built, not yet exploited" pattern `tool_node` itself
  already is). TTL'd (lazy expiry on access) and bounded
  (`session_max_sessions`, LRU eviction) so an abandoned call doesn't
  leak memory forever.
- **L2 (`response_cache.py`)**: exact-match — key is
  `(namespace, hash(normalize_query(query)))`, same normalization shape
  as `agents/router.py:_normalize`. Deterministic, TTL'd, LRU-evicted at
  a global `response_max_entries` cap. Always tried first: a hash lookup
  is cheaper and more precise than L3's embedding scan.
- **L3 (`semantic_cache.py`)**: embedding-similarity — reuses
  `rag/embeddings.py`'s `EmbeddingProvider` Protocol (default
  `LocalHashingEmbeddingProvider`, same dependency-free hashing trick
  `agents/router.py`'s own similarity tier uses), brute-force cosine
  scan per namespace (same design as
  `rag/vector_store.py:LocalVectorStore` — "O(n) search is fine at
  foundation scale," here bounded much lower, see "Latency" below),
  TTL'd and per-namespace-LRU-evicted.

`CacheManager` (`manager.py`) ties them together — `lookup_response()`
(L2 then L3), `store_response()` (writes both, grounded responses only),
`record_turn()` (L1), `invalidate_session()`/`invalidate_namespace()`/
`clear_all()`, `metrics()`. `build_cache_manager(config)` /
`get_cache_manager()` (`@lru_cache`) mirror `rag/retriever.py`'s
`build_retriever`/`get_retriever` pair exactly.

### Namespace/tenant isolation

Every tier's key includes a `namespace` (defaults to
`Settings.cache_default_namespace`, `AgentState["namespace"]` overrides
per turn). L1/L3 additionally isolate *capacity* per namespace (a
separate LRU bucket each), not just key scoping — one busy tenant can't
starve another's session history or semantic-cache working set. L2
shares a global capacity budget across namespaces (isolation is by key,
not by quota) — a deliberate, simpler tradeoff, since L2 is O(1)
regardless of size and doesn't have L3's per-namespace scan-cost
argument for isolating capacity too.

### Wiring: a pre-retrieval short-circuit, RAG route only

```
router --FAST----> fast -----------------------------------------> END
router --RAG-----> cache_lookup --HIT----------------------------> END
                          `--MISS--> retrieve -> generate -> cache_store -> END
router --TOOL----> tool (stub) -----------------------------------> END
router --FALLBACK-> fallback ---------------------------------------> END
```

`cache_lookup_node` (new) sits between `router` and `retrieve`, RAG
route only — FAST/TOOL/FALLBACK are already O(1) canned/stub responses
(ADR 0006), nothing there to cache. A hit returns straight through
`build_graph()`'s conditional edges to `END`, **never reaching
`retrieve_node`/`generate_node`** — proven by tests that make
`get_retriever`/`get_llm_provider` raise if ever called on a cache hit
(`tests/unit/test_graph.py`), the same "prove the skip, don't just
assert it" contract ADR 0006 established. A miss falls through to
`retrieve_node` exactly as if `cache_lookup_node` didn't exist.

`cache_store_node` (new) sits after `generate_node`, writing L2+L3 only
for a **grounded** response and always recording L1 turn history
(grounded or not). Never caches `_NO_EVIDENCE_RESPONSE` or
`_GENERATION_FAILED_RESPONSE` — caching either risks serving a stale
negative after the knowledge base is re-ingested or the LLM provider
recovers, a worse failure mode than one extra retrieval+generation call.

Both nodes fail soft (catch, log, degrade to a miss / skip the write) —
a cache is an optimization, never a correctness dependency, matching
every other node's error-handling contract in this graph.

`AgentState` gained `namespace` (input), `cache_hit`/`cache_tier`
(diagnostic, `agents/router.py:RouteDecision`'s own pattern) — absent
entirely on FAST/TOOL/FALLBACK turns, since `cache_lookup`/`cache_store`
are never reached there.

### Budget: 5ms, carved from retrieval's headroom (same move as ADR 0006)

`configs/latency_budgets.yaml` gained `cache_lookup: 5ms`. To keep
`total_ttfa_target` at 500ms, `retrieval` moved 110ms → 105ms — the same
"trim from measured headroom" move ADR 0006 made for `router`'s 10ms:
retrieval uses ~35.5ms p50 against even the trimmed 105ms (ADR 0004),
still ~70ms of real headroom.

### Semantic threshold: chosen empirically, not guessed

`tests/fixtures/cache_eval/queries.py` — 40 labeled `(query_a, query_b,
should_hit)` pairs across three categories: `paraphrase` (should hit,
16), `hard_negative` (shares real vocabulary, different question,
should **not** hit, 14), `unrelated` (should not hit, easy case, 10).
`scripts/evaluate_cache_threshold.py` sweeps candidate thresholds and
reports precision/recall/F1 at each — same methodology
`scripts/evaluate_router.py` used to tune `agents/router.py`'s own
similarity-tier threshold.

**Why precision over recall**: a false-positive L3 hit doesn't just
waste a retrieval call (the router's equivalent mistake, caught by
`generate_node`'s grounding refusal anyway) — it serves the caller a
*wrong* answer verbatim, no LLM in the loop to catch it. That's the same
fabrication CLAUDE.md rule 4 exists to prevent, just arriving via the
cache instead of the LLM. A false negative just costs one normal
retrieval+generation — the pre-cache baseline, not a new failure mode.

## Evaluation

### Threshold sweep (256-dim `LocalHashingEmbeddingProvider`, 40 pairs)

| threshold | precision | recall | F1 | accuracy |
|---:|---:|---:|---:|---:|
| 0.02–0.12 | 0.517 | 0.938 | 0.667 | 0.625 |
| 0.18 | 0.600 | 0.938 | **0.732 (best F1)** | 0.725 |
| 0.20–0.24 | 0.609 | 0.875 | 0.718 | 0.725 |
| 0.30–0.32 | 0.588 | 0.625 | 0.606 | 0.675 |
| **0.46–0.50** | **0.700** | **0.438** | 0.538 | 0.700 |
| 0.58–0.62 | **0.800 (best precision)** | 0.250 | 0.381 | 0.675 |
| 0.68–0.70 | 1.000 | 0.125 | 0.222 | 0.650 |

Raw score distributions by category: `paraphrase` 0.000–0.775 (mean
0.418), `hard_negative` 0.000–0.667 (mean 0.298), `unrelated`
0.000–0.160 (mean 0.056, cleanly separated — the *easy* case). The
`paraphrase`/`hard_negative` ranges overlap substantially — a
`hard_negative` pair sharing real words ("How do I reset my password?"
vs. "How do I reset my two-factor authentication?", shared tokens
`{reset, i, my}`) can score as high as a true paraphrase, because a
bag-of-words hashing embedder has no way to weigh "same question type"
against "shares vocabulary." **No threshold in the sweep reaches a
conventional 0.9 precision floor** — verified structural, not a tuning
gap (see "Limits").

**Chosen default: 0.46** — the lowest threshold in the sweep's
highest-*reasonable*-precision plateau (0.46/0.48/0.50 all measure
precision 0.700, recall 0.438, F1 0.538; statistically indistinguishable
at n=40, so the most permissive one was kept for slightly better
recall), **not** the sweep's best-F1 threshold (0.18, precision 0.600).
0.18 was rejected deliberately: at that threshold, 9 of 14
`hard_negative` pairs in this eval set misclassify as hits — a ~64%
false-hit rate on exactly the dangerous case, unacceptable given
CLAUDE.md rule 4. At 0.46, only 3 of 24 true negatives misclassify (2
`hard_negative`, 0 `unrelated`; 9 real `paraphrase`s are missed instead
— safe misses, since they just fall through to a normal RAG turn).

### Dimension: re-measured, not assumed

`scripts/evaluate_cache_threshold.py --dimension {128,256,384,512}`
produced **identical** precision/recall at every swept threshold across
all four — this dataset's vocabulary is too small for a higher
dimension to reduce hash-collision noise further. 256 was picked purely
for L3's latency cost (below), at zero accuracy loss, not because it's
somehow more "semantic" — it isn't; see "Limits."

### Latency

`scripts/benchmark_cache.py`, `cache_lookup_node()` via `LatencyTracker`
against the 5ms `cache_lookup` budget, 300 calls, mixed workload (exact
repeats -> L2, paraphrases -> L3, novel queries -> miss), 55% hit rate
(138 L2 / 27 L3 / 135 miss):

| | min | p50 | p95 | p99 | max | mean | budget | breaches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cache_lookup_node()` | 0.0093ms | 0.1033ms | 0.1404ms | 0.1575ms | 0.1771ms | 0.0689ms | 5ms | **0/300** |

p50 uses **~2% of the 5ms budget**, even including L3 scan cost. Raw
per-tier latency confirms where the time goes: L2 is a hash lookup
(p50 0.0033ms), L3 is the real cost (p50 0.0923ms at the tiny seed
scale above).

**L3's brute-force scan is the actual latency-bound resource**, and this
is where the 5ms budget genuinely constrained a design choice, not just
validated one: at 256-dim, scan cost is linear in entries-per-namespace,
~0.013ms/entry —

| entries in namespace | p50 | p99 | max |
|---:|---:|---:|---:|
| 128 | 1.649ms | 2.185ms | 2.290ms |
| 256 | 3.260ms | 4.086ms | 4.142ms |

At 256 entries (the *first* value tried — `LocalVectorStore`'s own
"tens of thousands of chunks" scale, naively reused), max latency
(4.14ms) already used 83% of the 5ms budget with zero headroom for
graph/GC/system jitter — this is a real, measured constraint, not a
hypothetical one. **`semantic_max_entries` default: 128** — p99 (2.185ms)
leaves >2x headroom under budget. `L2`'s `response_max_entries` (2000)
has no equivalent constraint, since it's an O(1) hash lookup regardless
of size.

## Consequences

**Easier:**
- A cache hit skips ~35.5ms retrieval + up to 150ms LLM TTFT entirely —
  proven, not just designed, by the same "make the provider factory
  raise" test pattern ADR 0006 established.
- `cache_lookup_node`'s own cost is negligible (p50 0.10ms against 5ms,
  0/300 breaches) even under a realistic mixed-tier workload.
- Metrics (hits/misses/evictions per tier, `CacheManager.metrics()`)
  give real observability into what's actually happening — not just "is
  caching on."
- Namespace isolation is a tested correctness property (unit +
  integration), not an assumption — two tenants asking the identical
  question never see each other's cached answer.

**Harder / open:**
- **L3 "semantic" is really lexical-overlap, not trained semantic
  similarity** — the same honestly-flagged limitation ADR 0006 already
  carries for the router's own similarity tier, now with sharper teeth:
  a cache false-positive is worse than a router false-positive (serves a
  wrong answer, not just an extra retrieval call). Precision tops out at
  0.700 in this evaluation (0.800 at a much lower-recall threshold, 1.0
  only at recall 0.125) — a real, bounded risk being shipped with eyes
  open, not zero-risk. `CACHE_SEMANTIC_EMBEDDING_PROVIDER=openai` trades
  this for real semantic accuracy at the cost of a network round trip
  that cannot fit the 5ms synchronous budget — not adopted here.
- **40 pairs is a small eval set** — same caveat ADR 0006's 80-item
  router dataset and ADR 0002/0003's RAG eval corpus already carry. Not
  a production-scale coverage claim.
- **L2's capacity cap is global, not per-namespace** — a very busy
  tenant could in principle evict a quieter tenant's L2 entries sooner
  than its own TTL would. Key isolation (correctness) is unaffected;
  only relative cache freshness under contention is. Not measured under
  real multi-tenant load, since no real traffic pattern exists yet.
- **L1's tool-output API has no writer yet** — `tool_node` (ADR 0006) is
  still a stub, so `SessionCache.set_tool_output`/`get_tool_output` are
  built and unit-tested but unused in production until Phase 3/5's real
  tool-calling nodes exist.
- **No cross-process/shared cache** — deliberately in-process only,
  consistent with `ARCHITECTURE.md`'s stated non-goal ("multi-tenant
  conversation persistence beyond in-memory/session state") and this
  codebase's "local/dependency-free by default" pattern
  (`LocalVectorStore`, `LocalHashingEmbeddingProvider`). Multiple worker
  processes each hold an independent cache — real for a single process,
  not yet a fleet-wide optimization.
- **Invalidation is manual** — `invalidate_namespace()` exists for "just
  re-ingested this tenant's KB," but nothing calls it automatically
  yet; `scripts/ingest_docs.py` doesn't currently invalidate the running
  process's cache after a re-ingest. TTL (10 minutes default) bounds the
  staleness window in the meantime.

## Limits

Same category as ADR 0006's own "Limits": this is foundation-phase
scaffolding, evaluated honestly against a small labeled set, not a
production-scale validation. The L3 precision ceiling (0.700) is the
load-bearing number to revisit before treating this cache tier as
risk-free — either with a larger/harder eval set, a real embedding
provider (accepting the latency tradeoff), or a design change (e.g.
requiring L3 hits to still pass a cheap grounding check before being
served, which would reintroduce cost this ADR's budget explicitly
avoided).

## Verdict: kept

Meets the task's stated requirements: three tiers (L1 session, L2
exact-match, L3 semantic) with TTL, explicit invalidation, namespace
isolation, and per-tier metrics; the L3 threshold chosen from a real
sweep against a labeled dataset, not hardcoded; wired into the
pre-retrieval hot path with a proven (not just designed) short-circuit
on hit; `cache_lookup_node` measured at p50 0.10ms / 0/300 breaches
against a 5ms budget. The one real, flagged risk — L3's bounded false-
positive rate from a dependency-free lexical-similarity embedder — is
reported honestly with its actual numbers, the same standard ADR 0006
held FALLBACK's 63.2% accuracy to, not hidden behind an aggregate hit-
rate number.
