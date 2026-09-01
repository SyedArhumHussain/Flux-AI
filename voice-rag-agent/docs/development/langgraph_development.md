# LangGraph Development Guide

Implementation guidance for `src/voice_rag/agents/` and
`src/voice_rag/llm/`. Read `CLAUDE.md` rules 1, 2, and 4 first — the graph
*is* the critical path, and every node on it inherits the latency and
grounding rules.

## Graph shape

Current — `router` is the entry point (`docs/adr/0006-fast-router.md`),
dispatching via `add_conditional_edges` on `state["route"]`. The RAG
route additionally passes through a cache check (`cache_lookup` —
`cache/`, `docs/adr/0007-multi-tier-caching.md`) before retrieval:

```python
router --FAST----> fast -----------------------------------------> END
router --RAG-----> cache_lookup --HIT----------------------------> END
                          `--MISS--> retrieve -> generate -> cache_store -> END
router --TOOL----> tool (real, mock backends -- ADR 0008) --------> END
router --FALLBACK-> fallback ---------------------------------------> END
```

Defined in `agents/graph.py` via `StateGraph(AgentState)`. `AgentState`
(`agents/state.py`) is the single state contract — flat, `TypedDict`,
checkpoint-friendly. `retrieve`/`generate` only execute on the RAG
route — the router (`agents/router.py`) decides that *before* either
runs, not as a downstream optimization. `cache_lookup` can additionally
skip them on a hit (`cache/manager.py:CacheManager.lookup_response()`);
`cache_store` writes a grounded result back for future turns.

### Adding a node

1. Write it as an `async def node(state: AgentState) -> dict`, returning
   only the keys it updates (LangGraph merges into state).
2. Decide deliberately whether it's on the critical path:
   - **On critical path** (blocks the reply): it must have a budget in
     `configs/latency_budgets.yaml` and be wrapped in
     `LatencyTracker.measure(...)`. Default answer to adding an
     unbudgeted blocking node is no — see `CLAUDE.md` rule 1/3.
   - **Off critical path** (logging, analytics, async citation
     verification after the response starts streaming): make that
     explicit in the node's docstring and in how it's wired (e.g., fired
     via `asyncio.create_task` rather than awaited inline).
3. Wire it with `graph.add_node(...)` / `graph.add_edge(...)` in
   `build_graph()`. Keep the topology readable — prefer a few clear nodes
   over many trivial ones.
4. Add a unit test for the node's contract (given a state, what does it
   return) before wiring in the real provider call — this stub-first
   pattern is how `retrieve_node`/`generate_node`/`tool_node` were all
   built, then made real in ADR 0004/0005/0008 respectively.

## Routing (`agents/router.py`)

**Implemented (2026-08-24)** — see `docs/adr/0006-fast-router.md` for the
full design and evaluation.

- ✅ `router_node` is the graph's entry point; `route_query()` classifies
  `user_transcript` into `Route.FAST`/`RAG`/`TOOL`/`FALLBACK`, two
  deterministic tiers (regex/keyword heuristics, then hashing-embedding
  similarity), **no LLM call**. Same "extremely low latency, deterministic
  where possible" bar as the reranking work (ADR 0003) — this codebase
  reaches for a heuristic/hand-rolled approach before a model call
  whenever one can clear the accuracy bar, and measures rather than
  assumes it does.
- ✅ **Adding a new route or pattern**: extend `_FAST_PATTERNS`/
  `_TOOL_PATTERNS`/`_FALLBACK_PATTERNS` (heuristic tier) or
  `_CANONICAL_EXAMPLES` (similarity tier) in `agents/router.py`, then
  re-run `scripts/evaluate_router.py` against
  `tests/fixtures/router_eval/` before merging — a pattern that "looks
  right" can still regress accuracy elsewhere (this happened during
  ADR 0006's own development: a plausible confidence-threshold change
  fixed one case and broke three others). Don't chase 100% on the eval
  set by adding ever-more-specific patterns for individual failing
  queries — see the ADR's "Limits" on why FALLBACK's novel-topic
  recognition is treated as an open, honestly-reported gap rather than
  something to overfit away.
- ✅ **RAG is the default**, not FALLBACK, when neither tier is
  confident — see `agents/router.py`'s module docstring for the full
  reasoning (attempting is safer than confidently declining, since
  `generate_node`'s own grounding refusal is an equally deterministic,
  non-fabricating backstop).
- ✅ New terminal nodes for non-RAG routes must degrade gracefully, not
  raise — `tool_node` is reachable from the live, compiled graph the
  moment routing exists (unlike `rag/retriever.py:NotImplementedRetriever`,
  a placeholder nothing calls live), so an unmatched TOOL intent
  (`cancel`/`book_schedule`/`update_account`) still returns the original
  fixed "not able to do that yet" response rather than crashing the
  turn — see "Tool execution" below for the two intents that are real.

## Tool execution (`tools/`)

**Implemented (2026-08-25)** — see `docs/adr/0008-tool-architecture.md`
for the full design and evaluation.

- ✅ `tool_node` selects a registered tool via
  `tools/registry.py:ToolRegistry.select_for_query()` (keyword overlap
  against `user_transcript`, independent of `agents/router.py`'s own
  pattern tags — the router's `check_status` heuristic can't
  disambiguate `customer_lookup` from `order_status` on its own).
- ✅ **Adding a new tool**: implement `tools/base.py:Tool`'s Protocol
  (`name`, `input_model`, `trigger_keywords`, `run()`, `render()`,
  `extract_arguments()`), register it in
  `registry.py:build_tool_registry()`. No `tool_node`/`agents/graph.py`
  changes needed — the whole point of the Protocol seam.
- ✅ **Strict timeouts are non-negotiable for tools specifically** —
  unlike `retrieve_node`/`generate_node` (which rely on
  `LatencyTracker` to *log* a budget breach), `tools/execution.py:execute_tool()`
  wraps every call in `asyncio.wait_for` and actually cancels a call
  that exceeds its timeout. A new tool that calls a real backend must
  not bypass this wrapper — call it through `execute_tool()`, never
  `tool.run()` directly.
- ✅ Only `types.TransientToolError` (and a timeout) are retried, bounded
  by `Settings.tool_max_retries`. A tool signaling a *permanent* failure
  (a validation bug, a malformed response — anything a retry can't fix)
  should raise a plain exception, not `TransientToolError` — retrying a
  permanent failure just burns hot-path latency budget.
- ✅ `response_is_grounded` for a tool result is `True` whenever the
  backend was genuinely consulted, found or not-found — not tied to
  whether a record existed. See ADR 0008's "Decision" for the reasoning
  (and the bug this exact confusion caused during implementation).

## Streaming generation (`llm/streaming.py`)

**Implemented (2026-08-24)** — see `docs/adr/0005-streaming-llm-generation.md`
for the full design and evaluation.

- ✅ `stream_response(query, context, provider=None)` is an
  `AsyncIterator[str]` — an async generator, so nothing (prompt build,
  provider resolution, the network call) runs until the caller asks for
  the first token; `generate_node` uses this to isolate TTFT precisely.
- ✅ **Grounding contract** (`CLAUDE.md` rule 4): `llm/prompts.py:build_system_prompt()`
  instructs the model to answer only from `context`, cite/imply sources
  naturally, and say it doesn't know when `context` is empty or
  insufficient — plus a code-level short-circuit in `generate_node` that
  skips the LLM entirely (no reliance on model compliance) when `context`
  is empty outright. See ADR 0005 for why both layers exist.
- ⚠️ **Not yet done**: hand off to TTS incrementally. `generate_node`
  currently drains the full stream into `state["response_text"]` before
  returning — there's no TTS consumer to hand tokens to yet (the voice
  loop above doesn't exist), so this was deferred rather than built
  against nothing. When the real voice loop lands, `stream_response()`
  should be consumed directly (clause-by-clause to Cartesia), not read
  back out of `AgentState` after the fact — see ADR 0005 "Limits."
- ✅ Provider selection is via `LLM_PROVIDER` (`.env`: `anthropic` |
  `openai`) — `llm/providers.py:StreamingLLMProvider` is the
  provider-agnostic `Protocol` (mirrors `rag/retriever.py`'s pattern
  exactly), so swapping providers doesn't touch the graph.

## State management

- `AgentState` fields are additive — when a new node needs new data, add
  a new optional key rather than repurposing an existing one for a
  different meaning.
- `history` carries prior turns for multi-turn context (Phase 3). Keep
  entries as plain dicts (role/content), not custom objects, for
  checkpoint compatibility.
- `latency_ms` is where per-stage timings get surfaced back into state for
  logging/observability — populate it from `LatencyTracker.results()`
  rather than hand-rolling separate timing.

## Error handling

- A node whose underlying provider fails should produce a state that lets
  the graph degrade gracefully rather than raising an unhandled exception
  mid-call. Define this behavior explicitly per node as it's implemented
  — don't leave failure behavior implicit. `retrieve_node` degrades to
  `retrieved_chunks: []` on a retrieval failure (ADR 0004); `generate_node`
  degrades to a fixed, non-fabricated response on a generation failure,
  and separately (not an error) skips the LLM call entirely when there's
  nothing to ground on (ADR 0005); `cache_lookup_node`/`cache_store_node`
  degrade to a miss / skip the write on any cache error — a cache is an
  optimization, never a correctness dependency (ADR 0007).

## What "done" looks like for Phase 1/2/3 graph work

- Every node on the critical path has a measured latency and a budget it
  respects (or an explicit, reviewed exception). ✅ `router_node` (ADR
  0006), `cache_lookup_node` (ADR 0007), `retrieve_node` (ADR 0004),
  `generate_node` (ADR 0005), and `tool_node` (ADR 0008) all do this
  today; `fast_node`/`fallback_node` are measured
  (`scripts/benchmark_router.py`) but deliberately don't have their own
  named `Stage` budget — see ADR 0006 for why. `tool_node` is the
  exception to that "O(1) template lookup" reasoning: it does real
  (mocked) work, so it earned a real budget (`Stage.TOOL_EXECUTION`,
  200ms) once that stopped being true.
- `response_is_grounded` is set by genuinely checking `retrieved_chunks`
  support the response, not defaulted to `True`. ⚠️ **Partially met**:
  it's genuinely computed (not defaulted), and the empty-evidence case is
  a hard, code-level guarantee — but it's still `bool(response_text)`, a
  shallow heuristic, not per-claim verification that the generated text
  is actually supported by the specific retrieved chunk. See ADR 0005
  "Limits" before treating this line item as fully satisfied.
- Graph topology and `AgentState` changes are reflected in
  `ARCHITECTURE.md`'s data-flow section when they change the shape of a
  turn.
