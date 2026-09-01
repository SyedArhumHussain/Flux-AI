# Architecture Decision Records

Short records of significant, non-obvious architectural decisions — the
"why," not the "what" (the code/ARCHITECTURE.md already show the what).

Add one when a decision:
- trades off latency vs. accuracy/quality on the critical path,
- picks one provider/library over a credible alternative for a
  non-obvious reason,
- changes the graph topology or `AgentState` shape in a way that affects
  future extensibility,
- deliberately deviates from a rule in `CLAUDE.md` (this should be rare
  and requires strong justification).

## Format

Create `NNNN-short-title.md` (zero-padded, sequential):

```markdown
# NNNN. Title

Date: YYYY-MM-DD
Status: proposed | accepted | superseded by NNNN

## Context
What forces/requirements led to this decision?

## Decision
What was decided.

## Consequences
What becomes easier or harder as a result. Include the latency/grounding
impact if relevant (see CLAUDE.md).
```

## Records

- [`0001-standalone-rag-foundation.md`](0001-standalone-rag-foundation.md) —
  building the RAG pipeline standalone and dense-only ahead of the
  Phase 1 voice loop / Phase 2 hybrid wiring.
- [`0002-hybrid-rrf-retrieval.md`](0002-hybrid-rrf-retrieval.md) — adding
  BM25 sparse retrieval and Reciprocal Rank Fusion (not an alpha-weighted
  blend); honest before/after evaluation (mixed at top_k=5, a clear win
  at top_k=3); measured `asyncio.gather` concurrency is currently a
  latency cost, not a benefit, at this CPU-bound scale.
- [`0003-lexical-reranking.md`](0003-lexical-reranking.md) — adding a
  dependency-free lexical second-stage reranking pass over hybrid
  retrieval (not a cross-encoder, to stay within the latency budget
  without a new heavy dependency); kept — MRR +0.021 at both top_k=5 and
  top_k=3 with zero Hit Rate regression, ~0.5ms p50 latency overhead,
  0/200 budget breaches.
- [`0004-wiring-retrieval-into-the-graph.md`](0004-wiring-retrieval-into-the-graph.md) —
  filling in `rag/retriever.py`'s reserved seam: `retrieve_node` now calls
  real hybrid+reranked retrieval instead of a stub. Kept — 35.5ms p50
  end-to-end against the 120ms budget (0/200 breaches), the gap vs. the
  standalone sync benchmark isolated to the already-documented (ADR 0002)
  `asyncio.gather` concurrency tax, not new overhead from the graph
  itself.
- [`0005-streaming-llm-generation.md`](0005-streaming-llm-generation.md) —
  `generate_node` is real: official-SDK-backed streaming (Anthropic/
  OpenAI, provider-agnostic like `rag/retriever.py`), grounding +
  voice guardrails enforced in the system prompt plus a deterministic
  code-level short-circuit on empty evidence, TTFT isolated and measured
  via `LatencyTracker`. Kept, with the real-provider network TTFT
  explicitly flagged as unmeasured — no `ANTHROPIC_API_KEY`/
  `OPENAI_API_KEY` was available; this project's own harness overhead
  (0.007ms) is measured and negligible against the 150ms budget.
- [`0006-fast-router.md`](0006-fast-router.md) — a deterministic,
  two-tier entry node (regex/keyword heuristics, then hashing-embedding
  similarity — no LLM call anywhere) classifying every turn into
  FAST/RAG/TOOL/FALLBACK before retrieval or generation run, with
  conditional edges that actually skip those nodes on non-RAG routes.
  Kept — 87.5% accuracy on an 80-item eval set (0.017 false TOOL rate,
  0.119 false RAG rate), 0/200 budget breaches at p50 0.009ms against a
  new 10ms budget; FALLBACK accuracy on novel out-of-scope topics
  (63.2%) is an honestly-reported open limitation, not hidden.
- [`0007-multi-tier-caching.md`](0007-multi-tier-caching.md) — a new
  `cache/` package (L1 session, L2 exact-match, L3 semantic) wired as a
  pre-retrieval short-circuit on the RAG route, budgeted at 5ms (carved
  from `retrieval`'s headroom, same move ADR 0006 made for `router`).
  L3's similarity threshold (0.46) chosen from a real precision/recall
  sweep (`scripts/evaluate_cache_threshold.py`) against a 40-pair labeled
  dataset, not hardcoded. Kept — `cache_lookup_node` measured at p50
  0.10ms / 0/300 breaches against the 5ms budget; L3's bounded false-
  positive rate (precision 0.700 at the shipped threshold) from the
  dependency-free lexical-similarity embedder is reported honestly as an
  open risk, not hidden behind an aggregate hit-rate number.
- [`0008-tool-architecture.md`](0008-tool-architecture.md) — a new
  `tools/` package (standalone `ToolRegistry`, two mock tools —
  `customer_lookup`/`order_status` — with typed Pydantic-validated
  inputs) behind `execute_tool()`, this codebase's first hard-timeout
  mechanism (`asyncio.wait_for`, not just a logged budget warning) plus
  bounded exponential-backoff retry on transient failures only. Wired
  into `agents/graph.py:tool_node`, unchanged topology. Kept — 30s
  simulated hang cut to ~182ms measured end to end through the compiled
  graph; `tool_node()` p50 5.15ms / 0/200 breaches against a new 200ms
  budget; closes ADR 0007's flagged "L1 tool-output cache has no writer
  yet" gap.
- [`0009-livekit-voice-layer.md`](0009-livekit-voice-layer.md) — a new
  `voice/` package: a real `livekit-agents` 1.x `Agent`/`AgentSession`
  (barge-in via the current, non-deprecated `turn_handling` API —
  corrected from the deprecated flat kwargs found in the Phase 0 design
  doc) wired to `agents/graph.py` through exactly one file
  (`voice/adapter.py`'s `LangGraphLLM`), so `agents/`/`rag/`/`cache/`/
  `tools/`/`llm/` have zero LiveKit awareness. Kept — the full existing
  test suite (373 tests) needed zero changes; 54 new tests against real
  SDK types, including a proof that barge-in cancellation reaches an
  in-flight LangGraph turn cleanly (not just a claim, since
  `asyncio.CancelledError` is `BaseException`, not `Exception`). No real
  STT/TTS/VAD provider is wired yet — an open, honestly-flagged gap, not
  hidden.
