# 0008. Tool architecture: strict-timeout, bounded-retry mock tool execution

Date: 2026-08-25
Status: accepted

## Context

`Route.TOOL`/`tool_node` have existed since the Fast Router (ADR 0006):
the router correctly classifies "check my order status," "cancel my
subscription," etc. as TOOL, but every TOOL-classified turn got the same
fixed `_TOOL_NOT_YET_SUPPORTED_RESPONSE` — the routing decision was real,
the action wasn't. `ROADMAP.md` Phase 3 listed "Tool-calling nodes for
actions beyond Q&A" as explicitly deferred; this closes that gap for two
concrete intents.

Not on `ROADMAP.md` as a numbered phase — the file stops at Phase 7
(caching). This ADR (and `ROADMAP.md`'s new Phase 8 section) documents
this the same way ADR 0006/0007 pulled Phase 6/7 forward ahead of the
written sequence: a task-directed request, flagged explicitly rather
than silently added.

This is also the first time this codebase needs a genuinely
side-effecting-*shaped* external call on the critical path. Every prior
provider call (`rag/retriever.py`, `llm/providers.py`) relies on
`utils/latency.py:LatencyTracker` to *measure and log a warning* on a
budget breach — it never actually cancels a slow call. A tool calling a
real backend (a real CRM/order-management system, once these mocks are
swapped for real integrations) can hang for reasons retrieval/LLM calls
don't: a downstream outage, a stuck connection pool, a backend that
never times out on its own. CLAUDE.md rule 1 ("no blocking I/O on the
hot path") needed a stricter enforcement mechanism here than "log it."

## Decision

### `src/voice_rag/tools/` — a new package, standalone by requirement

Peer to `cache/`/`rag/`/`llm/`, per `AGENTS.md`'s placement rule (real
tunable config, not generic infra):

```
tools/
  base.py            # Tool Protocol (structural, like Retriever/EmbeddingProvider/StreamingLLMProvider)
  types.py           # ToolResult, TransientToolError, ToolExecutionOutcome, BaseToolInput
  execution.py       # execute_tool() -- the timeout+retry wrapper
  extraction.py       # shared regex ID-extraction helper (deliberately simple mock NLU)
  registry.py         # ToolRegistry + build_tool_registry()/get_tool_registry()
  config.py           # ToolConfig (pydantic, from_env())
  customer_lookup.py  # CustomerLookupTool + CustomerLookupInput + mock in-memory DB
  order_status.py     # OrderStatusTool + OrderStatusInput + mock in-memory DB
```

`registry.py` is importable and testable with zero `agents`/`langgraph`
dependency (`registry = ToolRegistry(); registry.register(SomeTool())`)
— the task's explicit "standalone tool registry" ask, same independence
`rag/`'s standalone pipeline has from the graph (ADR 0001).

### `Tool`: a structural `Protocol`, same family as every other provider seam

```python
class Tool(Protocol):
    name: str
    input_model: type[BaseToolInput]
    trigger_keywords: frozenset[str]

    async def run(self, tool_input: BaseToolInput) -> ToolResult: ...
    def render(self, result: ToolResult) -> str: ...
    def extract_arguments(self, query: str) -> dict[str, Any]: ...
```

Mirrors `rag/retriever.py:Retriever`, `rag/embeddings.py:EmbeddingProvider`,
`llm/providers.py:StreamingLLMProvider` — `tool_node`/`ToolRegistry`
never hard-couple to a concrete tool class. A real-backend tool (Phase
3/5, once one exists) implements the same Protocol; nothing in
`tool_node` would need to change.

### Two mock tools, typed inputs, Pydantic-validated

`CustomerLookupInput`/`OrderStatusInput` extend `BaseToolInput`
(`model_config = {"extra": "forbid"}` — a malformed extraction result
fails validation loudly, not silently). Each has a `field_validator`
enforcing shape (3–32 chars, alphanumeric + hyphens) before the mock
"backend" (an in-memory dict) is ever consulted — CLAUDE.md rule 1's
"cheap correctness checks before expensive ones," applied to tool
arguments.

`_MOCK_CUSTOMERS`/`_MOCK_ORDERS`: small in-memory dicts standing in for
a real CRM/order-management call — "mock" per the task. Both tools
accept `simulated_latency_seconds`/`fail_next_n_calls` constructor knobs
(unused by the production registry, which uses defaults) so tests can
exercise real latency and real transient-failure behavior
deterministically, the same test-hook style
`tests/unit/conftest.py:FakeStreamingProvider` already uses.

### Tool selection: independent of the router's own pattern tags

`agents/router.py`'s TOOL heuristic (`check_status`) matches both order
*and* account/balance vocabulary in one regex — it can't tell
`customer_lookup` from `order_status`, and its similarity tier's
`route_pattern` is a free-text canonical example, not a clean tag
either. `ToolRegistry.select_for_query()` does its own keyword-overlap
match against `user_transcript` (reusing `rag/tokenize.py`, the same
tokenizer dense/BM25/the router's own similarity tier already share) —
decoupled from the router entirely, and directly testable
(`tests/unit/tools/test_registry.py`). No match -> the original
`_TOOL_NOT_YET_SUPPORTED_RESPONSE`, unchanged for `cancel`/
`book_schedule`/`update_account` — genuinely still unbuilt.

### Execution: hard timeout, bounded retry, permanent-vs-transient split

`execution.py:execute_tool()` — the first hard-timeout mechanism in this
codebase:

```python
async def execute_tool(tool, tool_input, *, timeout_seconds, max_retries, backoff_base_seconds):
    ...
    result = await asyncio.wait_for(tool.run(tool_input), timeout=timeout_seconds)
```

- **Timeout** (`asyncio.wait_for`, per attempt): a call that doesn't
  respond within `timeout_seconds` is cancelled, not merely logged.
- **Retry**: only `TransientToolError` and a timeout are retried, bounded
  by `max_retries`, exponential backoff
  (`backoff_base_seconds * 2**attempt`). Any *other* exception is
  treated as **permanent** and stops immediately — retrying a validation
  bug or a malformed response wastes real hot-path budget on a failure a
  second attempt can't fix.
- **Never raises**: always returns a `ToolExecutionOutcome`
  (`success`/`attempts`/`duration_ms`/`error_kind`), mirroring
  `cache/manager.py:CacheLookupResult`'s "always a value" shape — the
  task's "gracefully handle tool failures... rather than crashing"
  requirement starts here, not just at `tool_node`.
- **Structured logging** at every attempt boundary (key=value, this
  codebase's existing convention — `agents/router.py`/`agents/graph.py`'s
  own log calls), not just the final outcome — `tool=%s attempt=%d
  outcome=timeout|transient_error|permanent_error|success ...`.

`tool_node` wraps the whole retry loop in one more `asyncio.wait_for`
(`Settings.tool_overall_timeout_seconds`) as defense in depth — the
per-attempt timeout × attempts + backoff already bounds worst case
arithmetically, this catches a bug in that math rather than relying on
it alone.

### `tool_node`: four steps, each with its own graceful exit

1. **Select** (`ToolRegistry.select_for_query()`). No match ->
   `_TOOL_NOT_YET_SUPPORTED_RESPONSE`, `response_is_grounded: False`.
2. **Extract + validate** (`tool.extract_arguments()` then
   `tool.input_model(**args)`). `ValidationError` ->
   `_TOOL_INPUT_NOT_UNDERSTOOD_RESPONSE` ("I didn't catch an ID..."),
   `response_is_grounded: False` — no execution attempted at all.
3. **Check L1 cache** (`cache/session_cache.py`'s tool-output tier, via
   two new thin `CacheManager` wrappers — `get_cached_tool_output()`/
   `cache_tool_output()`, closing the exact gap ADR 0007 flagged:
   "tool-output API has no writer yet"). A hit skips execution
   (timeout/retry cost) entirely — `tool_execution` latency `0.0`, same
   "0.0 means no call was made" convention `generate_node`'s no-evidence
   path already uses.
4. **Execute** (`execute_tool()`, measured against the `tool_execution`
   `Stage`/budget via `LatencyTracker`). `outcome.success is False` (for
   any reason) -> `_TOOL_EXECUTION_FAILED_RESPONSE`, `response_is_grounded:
   False`. Success -> `tool.render(outcome.result)`, cached for next
   time, `response_is_grounded: True`.

`response_is_grounded` is `True` whenever the backend was **genuinely
consulted**, whether or not a record was found — "no such order exists"
is exactly as grounded an answer as "here's your order," since a real
lookup produced it. Only the failure paths (no tool matched, bad input,
backend unreachable) are ungrounded — no evidence was ever gathered.
This mirrors, not contradicts, `generate_node`'s contract: an empty
`retrieved_chunks` is ungrounded because nothing was retrieved; a
`found: False` `ToolResult` is grounded because something *was*
retrieved, and it was a definitive negative.

`AgentState` gained `tool_name`/`tool_success` (diagnostic, same
pattern as `cache_hit`/`cache_tier` — ADR 0007). Graph topology is
**unchanged**: `tool` still edges straight to `END`
(`build_graph()`); only the node's internal implementation changed.

### Budget: an independent 200ms stage, not carved from anywhere

Unlike `router`/`cache_lookup` (ADR 0006/0007, both carved from
`retrieval`'s headroom because they sit *before* retrieval on the *same*
RAG-route turn), TOOL is a mutually exclusive route — a turn takes TOOL
or RAG, never both — so `tool_execution_ms` doesn't need to share the
RAG path's budget. Sized from `tools/config.py:ToolConfig`'s own
worst-case arithmetic: 2 attempts × 0.08s timeout + 1 × 0.02s backoff =
0.18s, under both `tool_overall_timeout_seconds` (0.19s) and this 200ms
stage budget, with margin for node overhead (registry selection,
Pydantic validation, cache check, logging).

## Evaluation

### Unit + integration coverage

`pytest tests/unit/tools/` (69 tests: input validation, extraction,
registry selection, `execute_tool()` timeout/retry/permanent-vs-transient
behavior, both tools' `run()`/`render()`); `tests/unit/test_graph.py`
(9 new/updated tool-route tests, including a real `asyncio.sleep(10)`
hanging-tool test proving the timeout cuts it off end to end, not just
at the `execute_tool()` unit level); `tests/integration/tools/`
(7 tests: real multi-turn sessions, real L1 cache reuse and its
per-session isolation, a real transient-failure-then-recovery via the
shipped tools' own `fail_next_n_calls` hook — not a fake test double —
and concurrent `asyncio.gather`ed turns not interfering with each
other). **All pass.**

### Latency, `scripts/benchmark_tools.py`

`tool_node()` via `LatencyTracker` against the new 200ms budget, fresh
session per call (every call a real execution, never an L1 hit — the
representative worst case), 200 calls:

| | min | p50 | p95 | p99 | max | mean | budget | breaches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tool_node()` | 5.10ms | 5.15ms | 5.18ms | 5.19ms | 5.25ms | 5.15ms | 200ms | **0/200** |

p50 uses **~2.6% of the 200ms budget**. `execute_tool()` in isolation
(no graph/node overhead, zero-latency test tool) is p50 **0.0154ms,
mean 0.0153ms** — confirming the ~5.15ms above is almost entirely the
mock tools' own default *simulated* backend latency
(`simulated_latency_seconds=0.005`), not framework overhead.

**Timeout enforcement, measured through the full graph** (not just
`execute_tool()` in isolation): a tool that `asyncio.sleep(30.0)`s,
invoked via `tool_node()`, 20 calls:

| | min | p50 | p95 | max |
|---|---:|---:|---:|---:|
| hanging tool, full node | 181.4ms | 181.8ms | 181.9ms | 182.0ms |

A 30-second hang is cut to **~182ms** — matching the worst-case
arithmetic (2 × 80ms timeout + 20ms backoff = 180ms) almost exactly,
confirming the timeout mechanism, not luck, produces this number.

**Full-turn comparison, TOOL vs. FAST** (the cheapest route, ADR 0006),
100 calls each:

| route | p50 | mean |
|---|---:|---:|
| fast | 2.648ms | 2.761ms |
| tool (order_status) | 9.385ms | 9.877ms |

TOOL costs ~6.7ms more than FAST in this environment — almost entirely
the mock backend's own simulated 5ms latency plus router/logging
overhead, not the timeout/retry machinery itself (which added ~0.015ms
on the happy path per the `execute_tool()` isolation number above).

## Consequences

**Easier:**
- Two real, working tool intents (`customer_lookup`, `order_status`)
  behind a Protocol a future real-backend integration can implement
  without touching `tool_node`.
- A hung backend provably cannot hang a turn — measured (30s -> ~182ms),
  not asserted.
- Closes ADR 0007's explicitly-flagged gap: `SessionCache`'s tool-output
  API now has a real writer.
- The permanent-vs-transient retry split is directly tested (a
  `ValueError` burns 1 attempt, a `TransientToolError` burns up to
  `max_retries + 1`) — not just implied by the code.

**Harder / open:**
- **Slot extraction is a regex heuristic, not real NLU** — finds the
  first ID-shaped token in the transcript; no clarifying follow-up
  question, no spelled-out-number handling ("one oh oh one"), no
  disambiguation when a transcript contains two candidate IDs. A
  transcript with no ID-shaped token at all degrades to
  `_TOOL_INPUT_NOT_UNDERSTOOD_RESPONSE`, which is honest but not helpful
  — a real system would ask a follow-up question instead of a flat
  retry request. Out of scope here (a slot-filling/dialogue-state
  feature, not a tool-execution feature).
- **Tool selection is keyword-overlap, the same coarse-instrument
  category as the router's own similarity tier (ADR 0006) and the
  cache's L3 (ADR 0007)** — a query using neither tool's vocabulary gets
  no match even if it's a genuine, answerable intent for a *future*
  third tool that hasn't been registered yet (not a bug today, since
  only two tools exist and their keyword sets don't overlap by
  construction — but will need real disambiguation once more tools are
  added).
- **Only two of the router's four TOOL intents have real tools** —
  `cancel`/`book_schedule`/`update_account` still get the original
  graceful deflection. The routing decision was already real (ADR
  0006); this closes the gap for `check_status`-shaped intents only.
- **Timeout/retry defaults are reasoned, not load-tested** — 0.08s
  per-attempt / 1 retry / 0.02s backoff fits comfortably inside the
  200ms budget with margin, but no real backend (with real network
  variance, not a simulated fixed sleep) has been measured against
  them yet — same category of gap ADR 0005 flags for real LLM TTFT.
- **Concurrent-turn safety is tested at 3 simultaneous sessions**
  (`tests/integration/tools/test_tool_integration.py`), not load-tested
  at production concurrency — the two mock tools are stateless per call
  (no shared mutable state between invocations beyond the constructor's
  own fail-injection counters, which the production registry never
  triggers), so this is expected to hold, not independently stress-verified.

## Verdict: kept

Meets the task's explicit requirements: typed, Pydantic-validated inputs
(rejected before any execution is attempted); strict timeouts enforced
by `asyncio.wait_for`, not just logged (measured: a 30s hang becomes
~182ms); bounded retries on transient failures only, with structured
key=value logging at every attempt; `tool_node` never crashes the graph
on any failure mode (no match, bad input, timeout, exhausted retries —
all tested explicitly, including via a real `asyncio.sleep`-hanging tool
run through the full compiled graph, not just `execute_tool()` in
isolation). `tool_node()` measured at p50 5.15ms / 0/200 breaches
against a 200ms budget its own worst-case arithmetic justified before
any measurement was taken — the measurement then confirmed the
arithmetic, not merely a lucky number.
