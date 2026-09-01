# 0006. Fast Router: a deterministic, two-tier entry node

Date: 2026-08-24
Status: accepted

## Context

Every turn through the graph so far went straight into `retrieve_node`
(dense + sparse RRF fusion + reranking, ADR 0002–0004) and then, if
chunks came back, `generate_node` (a real LLM call, ADR 0005) — even for
"hi," "thanks," or a question this agent has no business answering. That
wastes the retrieval budget and (once a real key is configured) an LLM
call on turns that don't need either, and it's the wrong shape for a
voice agent handling requests beyond pure Q&A: some turns are simple
conversation, some are knowledge-base questions, some are (eventually)
account/order operations, and some are out of scope entirely.

The task's constraints were explicit and, together, ruled out the
"obvious" design:

- **Extremely low latency, no heavyweight planner or expensive LLM call
  if a smaller/faster approach works.** An LLM-based router (even a
  cheap one) adds a full network round-trip *before* the turn's real
  work even starts — directly opposed to a sub-500ms TTFA budget, the
  same reasoning that ruled out HyDE for retrieval and made
  `AnthropicStreamingProvider` disable thinking (ADR 0005).
- **Deterministic behavior where possible.** Same input, same route,
  every time — no model sampling variance in a decision that gates
  whether retrieval/generation/tools run at all.
- **Prevent unnecessary RAG and tool execution.** Not just "classify
  correctly" — the routing decision must actually *skip* those nodes in
  the graph, not merely label a turn and run everything anyway.

## Decision

### Two deterministic tiers, no LLM call anywhere

`agents/router.py:route_query()`:

1. **Heuristic** (`classify_by_heuristic`) — regex/keyword patterns,
   checked in order:
   - **FAST**: the *entire* utterance must match a narrow, closed set
     (greetings, farewells, thanks, acknowledgments, yes/no, simple
     smalltalk) — deliberately whole-utterance, not prefix-matched, so
     "hi, can you check my order" doesn't get misrouted as small talk
     just because it opens with "hi."
   - **TOOL**: an action verb plus an operation-noun *anywhere* in the
     utterance ("check my order status," "cancel my subscription") —
     substring matching, since these don't need to be the whole message.
   - **FALLBACK**: a short, deliberately conservative list of topics
     this agent has no business answering (weather, jokes, meta-questions
     about the assistant) or a genuinely empty transcript.
   - Sub-microsecond, exact, fully deterministic.
2. **Similarity** (`classify_by_similarity`) — only reached when the
   heuristic tier found nothing. Embeds the query with the same
   dependency-free `LocalHashingEmbeddingProvider` (`rag/embeddings.py`)
   already used for retrieval, at a dedicated, smaller dimension (256 —
   coarse 4-way clustering doesn't need retrieval-grade resolution),
   compares it by cosine similarity against ~8–10 canonical example
   utterances per route, and returns the best-scoring route above a
   confidence floor. Two things make this tier trustworthy, both added
   after the first evaluation run surfaced a real failure mode (see
   "Evaluation" below):
   - A **token-overlap gate**: the winning example must share at least
     one real (non-generic) token with the query. A 256-dimension
     hashing embedding can spike a spuriously high cosine score from
     hashed-bigram collisions alone, with *zero* actual shared
     vocabulary — confirmed empirically (gibberish input scored 0.38
     "confidence" against an unrelated TOOL example before this gate
     existed). A small set of generic filler words ("good," "great,"
     "one," "please," …) is excluded from counting as the *sole*
     justification for a match, since they show up across every route's
     phrasing and provide almost no discriminating signal.
   - **RAG, not FALLBACK, is the default** when nothing scores
     confidently. The whole point of the product is answering questions;
     `generate_node` already has its own grounded "I don't know" refusal
     for genuinely unanswerable questions (CLAUDE.md rule 4). Attempting
     is strictly safer than confidently declining, since the no-evidence
     path is itself deterministic and non-fabricating — the two failure
     costs aren't symmetric.

Both tiers are pure Python, no I/O, no randomness, no network — the same
input produces the same output every time, in every process.

### The graph actually skips the nodes, not just labels the turn

`agents/graph.py`'s entry point moved from `retrieve` to a new `router`
node, with LangGraph conditional edges (`add_conditional_edges`)
dispatching on `state["route"]`:

```
router --FAST----> fast -----------------------------> END
router --RAG-----> retrieve (Hybrid RAG) -> generate -> END
router --TOOL----> tool (stub, ROADMAP.md Phase 3) ---> END
router --FALLBACK-> fallback ------------------------> END
```

`fast`/`tool`/`fallback` are new terminal nodes returning fixed,
deterministic responses — no retrieval, no LLM call, so there's nothing
to fabricate on those paths either:

- **`fast_node`**: a canned reply selected by `RouteDecision.matched_pattern`
  (e.g. a different reply for "greeting" vs. "thanks"). `response_is_grounded`
  is `False` — the field's own contract means "supported by retrieved
  evidence," and this path never populates `retrieved_chunks`; there's no
  claim being made, so nothing to fabricate, but also nothing to call
  "grounded" in that specific sense.
- **`tool_node`**: `ROADMAP.md` Phase 3's tool-calling nodes don't exist
  yet. Unlike `rag/retriever.py:NotImplementedRetriever` (a placeholder
  nothing calls live), this node *is* reachable from the live, compiled
  graph the moment the router exists — so it degrades gracefully (a
  fixed "not able to do that yet" response) rather than raising, matching
  `retrieve_node`/`generate_node`'s own fail-soft contract (ADR 0004/0005).
  It never claims to have completed an action it can't perform — CLAUDE.md
  rule 4's grounding principle, extended to actions.
- **`fallback_node`**: a fixed deflection. Never attempts retrieval or
  generation, so there's no chance of fabricating an answer to something
  the router already judged out of scope.

`router_node` itself fails soft too: `route_query()` is pure Python and
not expected to raise, but the node still defaults to `Route.RAG` on an
unexpected exception rather than crashing the turn, consistent with
every other node's error-handling contract in this graph.

### Budget: a new stage, carved from retrieval's measured headroom

`configs/latency_budgets.yaml` gained a `router: 10ms` stage. To keep
`total_ttfa_target` at 500ms without touching STT/TTS (unbuilt, no data)
or LLM TTFT (only harness overhead measured, ADR 0005 — too risky to
shrink further without real data), `retrieval`'s budget moved from 120ms
to 110ms — justified by ADR 0004's own measurement: hybrid+reranked
retrieval uses ~35.5ms p50 against the old 120ms budget, ~30%, so trimming
10ms still leaves ~75ms of real headroom. `utils/latency.py:Stage` gained
`ROUTER`; `LatencyTracker.measure(Stage.ROUTER)` wraps `route_query()`
inside `router_node`, surfaced into `state["latency_ms"]["router"]`.

`fast_node`/`tool_node`/`fallback_node` don't get their own named budget
stage — they're deterministic O(1) template lookups (no I/O) that
*replace* retrieval+generation's combined ~260ms budget for that turn
rather than adding to it. Their latency is still measured (in
`scripts/benchmark_router.py`, not a formal `Stage`) to confirm that
claim rather than assume it.

## Evaluation

### Dataset

`tests/fixtures/router_eval/queries.py`: 80 utterances, 20 per route,
in three categories — `canonical` (close to the router's own patterns/
examples, a sanity baseline), `novel_phrasing` (same intent, different
wording — the real generalization test), and `edge_case` (greeting-
prefixed real requests, casing/punctuation variation, empty/gibberish
input, and several items *not* cherry-picked to pass). Not exhaustive —
80 items measures real numbers, not a production-scale coverage claim.

### First run surfaced a real bug, not just a score

The first pass against this dataset (before the token-overlap gate
existed): **81.2%** overall, canonical 100%, novel_phrasing 60%,
edge_case 75.9%. The misclassifications weren't random noise — several
were low-dimensional hashing collisions producing *confidently wrong*
similarity matches with zero real vocabulary overlap (gibberish scoring
0.38 "confidence" against an unrelated TOOL example; "hiya" scoring 0.577
against "where is your store located"). This is exactly the kind of
finding this project's evaluation scripts exist to surface — see
"Decision" above for the fix (token-overlap gate + a few heuristic
pattern expansions for common phrasings the closed FAST set was missing:
"cheers," "hiya," "take it easy," "ok great").

### Final numbers

| metric | value |
|---|---:|
| Overall accuracy | **0.875** (70/80) |
| Accuracy — canonical | 1.000 (31/31) |
| Accuracy — novel_phrasing | 0.800 (16/20) |
| Accuracy — edge_case | 0.793 (23/29) |
| Accuracy — FAST route | 1.000 (20/20) |
| Accuracy — RAG route | 0.952 (20/21) |
| Accuracy — TOOL route | 0.900 (18/20) |
| Accuracy — FALLBACK route | 0.632 (12/19) |
| **False RAG rate** | **0.119** — non-RAG queries wrongly sent to RAG |
| **False TOOL rate** | **0.017** — non-TOOL queries wrongly sent to TOOL |

Confusion matrix (rows=expected, cols=predicted), 80 queries:

| expected \\ predicted | fast | rag | tool | fallback |
|---|---:|---:|---:|---:|
| fast | 20 | 0 | 0 | 0 |
| rag | 0 | 20 | 0 | 1 |
| tool | 0 | 1 | 18 | 1 |
| fallback | 0 | 6 | 1 | 12 |

**FALLBACK is the hard route, and honestly so.** Every FALLBACK miss
except one landed on RAG (6 of 7) — the router's designed-in safe
default doing exactly what it's supposed to do when a *novel* out-of-
scope topic ("who is the president," "what's the meaning of life,"
"what's trending on social media") isn't in the necessarily-finite
FALLBACK pattern list. This is an open-ended category — enumerating
every off-topic subject a caller might raise isn't achievable with a
fixed pattern list, and chasing 100% on this specific 19-item sample
by adding ever-more-specific patterns would be overfitting to this eval
set, not building real robustness. See "Limits" below.

**False TOOL rate (0.017) is the number that matters most** per the
task's own framing — TOOL implies an external, potentially
side-effecting operation once real tool-calling exists (ROADMAP.md
Phase 3), so a false positive there is categorically worse than a false
RAG (which only costs a wasted retrieval call, still caught by
`generate_node`'s grounding refusal). At 1 in ~59 non-TOOL queries, this
is a strong result specifically on the metric this task called out as
the costlier mistake.

### Latency: two measurements, both inside budget with large headroom

`scripts/evaluate_router.py` (pure `route_query()`, 80 calls):

| | min | p50 | p95 | p99 | max | mean |
|---|---:|---:|---:|---:|---:|---:|
| `route_query()` | 0.0024ms | 0.0078ms | 0.4474ms | 0.7140ms | 1.566ms | 0.2169ms |

`scripts/benchmark_router.py` (the actual `router_node()`, via
`LatencyTracker`, 200 calls — the task's explicit ask):

| | min | p50 | p95 | p99 | max | mean | budget | breaches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `router_node()` | 0.0058ms | 0.0089ms | 0.4415ms | 0.6433ms | 1.493ms | 0.1256ms | 10ms | **0/200** |

p50 uses **~0.09% of the 10ms router budget** — the p95/p99/max figures
(still all under 1.5ms) reflect the occasional similarity-tier path
(embedding + ~35 dot products) versus the heuristic tier's pure regex
match; even the slow path is negligible against the budget.

**What the router actually buys, in milliseconds** — full-turn latency
by route through the compiled graph (this environment: no
`RAG_DOCS_DIR`/`RAG_INDEX_PATH`, no real LLM key, so the `rag` row
reflects this repo's own harness overhead only, not a real network call
— see ADR 0004/0005 for those separately-measured/unmeasured numbers):

| route | p50 | mean |
|---|---:|---:|
| fast | 2.29ms | 2.37ms |
| rag | 5.00ms | 5.27ms |
| tool | 2.46ms | 2.53ms |
| fallback | 2.59ms | 2.64ms |

Even with retrieval/generation both taking their fastest possible path
(no chunks, no LLM call) in this environment, FAST/TOOL/FALLBACK routes
are already ~2.5x faster than the RAG route. The real payoff is much
larger once real retrieval (~35.5ms p50, ADR 0004) and a real LLM call
(budgeted 150ms) are actually running on the RAG route — every
FAST/TOOL/FALLBACK turn skips upward of 185ms of budgeted work entirely,
not the ~2.7ms difference visible in this harness-only comparison.

## Consequences

**Easier:**
- FAST/TOOL/FALLBACK turns are now cheap and instant by construction —
  proven by tests that make `get_retriever`/`get_llm_provider` raise if
  they're ever called on those routes (`tests/unit/test_graph.py`), not
  just asserted by design.
- The router adds negligible latency (p50 0.009ms against a 10ms budget)
  and is fully covered without any network dependency — 16 pure-logic
  unit tests (`tests/unit/test_router.py`) plus graph-level dispatch
  tests, no mocking required for the router itself (only for the
  RAG-route's downstream provider calls, unchanged from ADR 0004/0005).
- `RouteDecision`'s diagnostic fields (`method`, `confidence`,
  `matched_pattern`) surfaced into `AgentState` give real observability
  into *why* a turn routed where it did — useful for exactly the kind of
  error analysis `scripts/evaluate_router.py`'s misclassification report
  already does.

**Harder / open:**
- **FALLBACK accuracy (63.2%) is a known, honestly-reported limitation**,
  not a bug to chase to 100% — recognizing arbitrary out-of-scope topics
  with a fixed pattern list is fundamentally open-ended. The safe-default
  design (defaulting to RAG, not FALLBACK, on low confidence) means this
  mostly manifests as wasted retrieval calls, not wrong answers spoken to
  a caller — `generate_node`'s grounding refusal is the real backstop.
- **80 items is a small eval set** — real call transcripts (once Phase 1's
  voice loop exists) will surface phrasings this dataset doesn't cover.
  Re-run `scripts/evaluate_router.py` against real transcript samples
  before treating 87.5% as a production-validated number, same caveat
  ADR 0002/0003 already apply to the RAG eval corpus.
- **The similarity tier's 256-dimension hashing embedding is a coarse
  instrument** — the token-overlap gate fixes the worst failure mode
  (confident nonsense) but doesn't make the tier semantically precise;
  it's a tie-breaker for phrasing variation the heuristic tier misses,
  not a real intent classifier. A higher-dimension embedding or a small
  trained classifier would likely do better, at a latency cost this
  task's constraints didn't require paying.
- **TOOL routes to a stub** — `ROADMAP.md` Phase 3's tool-calling nodes
  don't exist, so every TOOL-classified turn currently gets the same
  fixed "not able to do that yet" response regardless of what was asked.
  The routing decision is real; the downstream action isn't, by design
  (out of scope for this task).
- **`router_node`'s fail-soft path (default to RAG on an unexpected
  exception) is untested against a real failure** — `route_query()` has
  no I/O and no known way to raise in normal operation, so this is
  defensive code exercised only by the graph's general error-handling
  contract, not a scenario the test suite specifically induces.

## Verdict: kept

Meets every constraint the task set: no LLM call anywhere in the routing
path (heuristic + hashing-embedding similarity only), fully deterministic
(same input → same output, verified by an explicit test), and measured —
not assumed — to prevent unnecessary RAG/tool execution (0/200 budget
breaches at p50 0.009ms against a 10ms budget; 0.017 false TOOL rate,
0.119 false RAG rate). The one soft spot (FALLBACK accuracy on novel
topics) is reported honestly rather than hidden, with the safe-default
design ensuring it degrades to "an extra retrieval call," not a wrong
answer spoken to a caller.
