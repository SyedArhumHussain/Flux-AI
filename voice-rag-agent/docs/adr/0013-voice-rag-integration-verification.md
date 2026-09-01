# 0013. Voice-RAG integration verification: closing the telemetry gap

Date: 2026-08-29
Status: accepted

## Context

ADR 0009/0010/0012 finished wiring every component (LiveKit orchestration,
Deepgram STT + Silero VAD, LangGraph, Hybrid RAG, streaming LLM, Cartesia
TTS) — no unwired provider slot remains. This task ("Phase 13") is a
verification pass on top of that, not new component work: confirm the
critical path has no blocking synchronous calls, confirm RAG/LangGraph
tests stay isolated from LiveKit, and confirm structured telemetry
actually captures the six numbers the product's latency budget
(`configs/latency_budgets.yaml`) is defined in terms of — `stt_final_ms`,
`router_ms`, `retrieval_ms`, `llm_ttft_ms`, `tts_first_audio_ms`,
`total_response_ms`.

`ROADMAP.md` has no "Phase 13" entry — same as Phase 7/8/9's own
precedent (pulled forward, flagged explicitly rather than silently
backfilled), this is a new phase this session's task named, not a
renumbering of anything already scoped.

**The first two checks passed as-is; the third did not.** Inspecting
`agents/graph.py` and `voice/adapter.py` (this task's explicit "before
executing" ask) confirmed:

1. **No blocking I/O on the critical path.** Every provider call
   (`retrieve_node` → `get_retriever().retrieve()`, `generate_node` →
   `stream_response()`, `tool_node` → `execute_tool()`) is `async`,
   `run_turn()` calls `graph.ainvoke()`, and `LangGraphLLMStream._run()`
   awaits it — no `time.sleep`, no synchronous `requests`/`httpx` call,
   anywhere in `agents/`, `rag/`, `llm/`, `cache/`, `tools/`, or `voice/`.
   The one file-I/O call on this codebase's disk (`rag/vector_store.py`'s
   `path.open()`, for `save()`/`load()`) only ever runs inside
   `rag/retriever.py:build_retriever()`, which `get_retriever()`
   (`@lru_cache`) calls once at process/first-use time — confirmed by
   `build_retriever()`'s own docstring and by grepping for every caller,
   not assumed. `retrieve_node` never triggers it (ADR 0004's original
   contract, re-verified here, not re-decided).
2. **RAG/LangGraph tests stay isolated from LiveKit.** `grep -rn "^import
   livekit\|^from livekit" agents rag llm cache tools` returns nothing —
   `voice/adapter.py` remains the only file importing both `livekit.agents`
   and `voice_rag.agents.graph` (ADR 0009's decoupling contract, unchanged
   by this task). Running `tests/unit/test_graph.py` +
   `tests/unit/{rag,llm,cache,tools}` + the matching `tests/integration/`
   trees in isolation (no `tests/unit/voice/` in the invocation) passes
   (352 passed, 7 skipped) with zero LiveKit involvement.
3. **Structured telemetry did not, in fact, produce these six numbers.**
   `utils/latency.py:LatencyTracker`/`Stage` declares
   `STT_FINAL_TRANSCRIPT` and `TTS_TTFB` members with real budgets, but
   nothing in the codebase ever calls
   `tracker.measure(Stage.STT_FINAL_TRANSCRIPT)` or
   `tracker.measure(Stage.TTS_TTFB)` — real STT/TTS latency has only ever
   gone through a *separate* instrument, `voice/metrics.py:VoiceMetricsTracker`
   (`stt_summary()`/`tts_summary()`, added by ADR 0010/0012), which has no
   visibility into the graph's own `router`/`cache_lookup`/`retrieval`/
   `llm_ttft` numbers (`state["latency_ms"]`, logged only as an opaque
   aggregate `duration_ms` by `adapter.py:LangGraphLLMStream._run()`).
   Two disconnected instruments, and **no `total_response_ms` existed
   anywhere** — `PROJECT_STATUS.md`'s own Phase 1 checklist already named
   this gap ("the in-graph `Stage.STT_FINAL_TRANSCRIPT`/`Stage.TTS_TTFB`
   `LatencyTracker` instruments themselves are still not wired to a real
   number"); this task's telemetry-verification step is what actually
   confirmed it, not just repeated the prior claim.

Per CLAUDE.md ("measure, don't guess" / "any PR touching `agents/graph.py`,
`voice/` must show the latency impact"), the honest finding is reported
here rather than the task's premise ("verify LatencyTracker correctly
captures...") being rubber-stamped — and then closed, since it's a
small, well-contained gap directly in this task's own scope, not a
redesign.

## Decision

### Correlate, don't merge, the two instruments

`LatencyTracker` stays exactly as it is — a fresh, per-node-call instance
per `agents/graph.py` node, the pattern every prior ADR (0004/0006/0007/
0008) already established and every benchmark script already measures
against. Rewriting it into a cross-request, session-spanning tracker
would be a bigger change than this task's scope, and would blur the
"per-node, per-call" contract that makes `scripts/benchmark_*.py` able to
isolate one stage's overhead precisely.

Instead, `VoiceMetricsTracker` (already the transport-layer instrument,
already session-scoped, already the thing `session.py`'s event handlers
feed) gains the correlation:

```python
def record_graph_latency(self, latency_ms: dict[str, float]) -> None: ...
def total_response_summary(self) -> dict[str, float | int]: ...
```

`adapter.py:LangGraphLLMStream._run()` calls `record_graph_latency(
result["latency_ms"])` right after `run_turn()` returns — the graph's own
`router`/`cache_lookup`/`retrieval`/`llm_ttft`/`tool_execution` numbers,
whichever the route actually populated. The tracker holds this as
*pending* until the next `on_conversation_item_added()` call delivers
that same turn's `tts_node_ttfb` (ADR 0012's real SDK signal) — at which
point `_consolidate_turn_latency()` combines `stt_final_ms` (the most
recent completed STT latency), the pending graph numbers, and
`tts_first_audio_ms` into one `total_response_ms`, logs one structured
`voice_turn_latency_summary` line carrying every one of the task's six
named fields, and clears the pending state.

**The correlation is a same-session, one-turn-at-a-time assumption** —
the most recent completed STT latency belongs to the transcript that
triggered the graph call whose result is pending, and there is at most
one call in flight per session (`AgentSession` finalizes and processes
one turn before the next `LLM.chat()` is invoked). This is not a new
assumption introduced here: `_stt_partial_started_at` being single-valued
already relies on the same sequential-turn property. A route with no
LLM/retrieval involvement (FAST, or a TOOL route with no TTS attached)
simply contributes `0.0` for the fields it never populated
(`dict.get(key, 0.0)`), not a fabricated number.

### `metrics_tracker` threaded through the one existing seam

`build_agent(..., metrics_tracker=...)` → `LangGraphLLM(...,
metrics_tracker=...)` → `LangGraphLLMStream(..., metrics_tracker=...)` —
the same `VoiceMetricsTracker` instance `entrypoint.py` already builds via
`register_event_handlers()` (unchanged), now also passed into
`build_agent()` alongside `stt`/`tts`/`vad`. `None`-able like those three:
a `LangGraphLLM` constructed without one (every existing unit test does
this) simply never calls `record_graph_latency()`, and behaves exactly as
before this change — zero effect on `agents/graph.py`, and the
`voice/adapter.py`-is-the-only-LiveKit/LangGraph-coupling-point contract
(ADR 0009) is unaffected, since `metrics.py` imports neither `livekit`
nor `agents.graph`.

### The consolidated log line, and where the p50/p95 rollup surfaces

```
voice_turn_latency_summary session_id=... stt_final_ms=... router_ms=...
cache_lookup_ms=... retrieval_ms=... llm_ttft_ms=... tool_execution_ms=...
tts_first_audio_ms=... total_response_ms=... budget_ms=500.0 within_budget=...
```

`cache_lookup_ms`/`tool_execution_ms` ride along as bonus fields (real
budget stages `configs/latency_budgets.yaml` already defines) alongside
the task's six named ones — not a substitute for them. A breach of the
500ms `total_ttfa_target` budget (mirrored here as
`total_response_budget_ms`, the same "independent literal" posture
`stt_budget_ms`/`tts_budget_ms` already use) logs
`voice_turn_latency_exceeded` as a warning, matching every other
budget-breach log line in this codebase (`CLAUDE.md`: "a stage that
exceeds its budget must be logged as a warning at minimum... do not
downgrade these warnings to debug").

`total_response_summary()` (`count`/`mean_ms`/`p50_ms`/`p95_ms`/`max_ms`,
the same `_rollup()` shape `summary()`/`stt_summary()`/`tts_summary()`
already share) is read into the pre-existing session-close
(`session.py:_on_close`) and shutdown-summary (`entrypoint.py:
_log_final_summary`) log lines, alongside the `thinking_*`/`stt_*`/`tts_*`
fields those lines already carried.

### Simulated end-to-end verification: `scripts/benchmark_voice_integration.py`

New script, matching the existing `scripts/benchmark_*.py` convention
(argparse `--runs`, no pytest fixtures). Drives the *real* production
path — `voice/adapter.py:run_turn()` (the same function
`LangGraphLLMStream._run()` calls) into the real compiled graph
(`agents/graph.py:compile_graph()`) against the real fixture RAG corpus
(`tests/fixtures/rag/`) — across all three reachable routes (FAST/RAG/
TOOL), then feeds each result into the real `VoiceMetricsTracker`
consolidation path, exactly as production wiring does. STT/TTS timings
are synthetic (`time.sleep`-free `asyncio.sleep` standing in for
Deepgram/Cartesia, since no real provider key is available in this
environment — same honestly-flagged gap ADR 0005/0010/0012 already
carry); routing, retrieval, and the graph's own `LatencyTracker` numbers
are not simulated — they're the real code running against the real
fixture corpus.

## Evaluation

- `pytest tests/`: **477 passed, 7 skipped** — the prior 468 unchanged,
  plus **9 new** (`test_metrics.py`: 6 covering `record_graph_latency()`/
  consolidation/budget-breach; `test_adapter.py`: 2 covering the
  `metrics_tracker` handoff and its optionality; `test_entrypoint.py`: 1
  confirming the same tracker instance reaches `LangGraphLLM`). Zero
  modifications to any file under `agents/`, `rag/`, `cache/`, `tools/`,
  `llm/` — the isolation claim holds by a zero-diff run, not just by
  design.
- `pytest tests/unit/test_graph.py tests/unit/{rag,llm,cache,tools}
  tests/integration/{rag,llm,cache,tools}` run standalone (no
  `tests/unit/voice/`): **352 passed, 7 skipped** — proves the isolation
  claim directly, not just by absence of an import.
- `ruff check`/`ruff format --check` on every new/changed file — clean.
  Two pre-existing findings surfaced when linting the whole repo
  (`utils/latency.py:89`, `main.py:32`) predate this session and are
  outside every file this task touched — left untouched, per the same
  scoping convention every prior ADR in this project has followed.
- **Simulated end-to-end run**, `scripts/benchmark_voice_integration.py
  --runs 50` (150 simulated turns, 50 per route): `total_response_ms`
  p50 ≈101ms, p95 ≈124-131ms, max ≈137ms against the 500ms budget —
  **0/150 breaches**. Per-component numbers landed exactly where
  expected: `retrieval_ms` real and non-zero on RAG-route cache misses
  (~24ms, consistent with ADR 0004's own ~35.5ms p50 finding at a
  different corpus/run), `tool_execution_ms` real and non-zero on the
  TOOL route (~5ms, consistent with ADR 0008's own 5.15ms p50), and
  `llm_ttft_ms` near-zero — expected, not a bug: the in-process fake
  token stream (no real `ANTHROPIC_API_KEY`/`OPENAI_API_KEY` in this
  environment) has no network round-trip to measure, the same "only
  harness overhead is measurable without a key" finding ADR 0005 already
  reported.

## Consequences

**Easier:**
- A single log line (`voice_turn_latency_summary`) now answers "what did
  this specific turn actually cost, broken down by stage" — previously
  this required correlating two different loggers' output by hand (or,
  for the STT/TTS half, wasn't correlated to the graph's numbers at all).
- `total_response_summary()`'s p50/p95/max rollup gives an operator (or a
  future dashboard, `ROADMAP.md` Phase 4) one number to alert on against
  the product's actual north-star metric (TTFA, `CLAUDE.md` rule 1),
  instead of three separate instruments that never added up to it.
- `scripts/benchmark_voice_integration.py` is a repeatable, no-credentials
  smoke test of the whole wired pipeline (routing → retrieval/tool
  execution → generation → telemetry consolidation) — useful for the next
  session's regression check even before real STT/TTS/LLM credentials
  exist in this environment.

**Harder / open:**
- **The correlation is best-effort, not transactionally exact.** If a
  session ever has two calls genuinely in flight at once (not possible
  today — `AgentSession` finalizes one turn before starting the next —
  but worth naming), `record_graph_latency()`'s "last write wins" pending
  slot would misattribute. Flagged, not a live bug given today's
  sequential-turn contract.
- **Still no real STT/TTS/LLM credentials exercised in this environment**
  — unchanged from ADR 0005/0010/0012. The consolidated telemetry path
  itself is proven correct against real graph execution + synthetic
  transport timings; the *actual* numbers a real call would produce
  remain unmeasured here, same open item every prior ADR in this project
  carries forward.
- **No real LiveKit server round-trip has ever been exercised** —
  unchanged from ADR 0009/0010/0012; still true here. This task verifies
  the pipeline's internal wiring and telemetry, not a live call.

## Limits

This closes the specific "declared telemetry fields with no real
capturing code behind two of them, and no consolidated total" gap this
task's verification step surfaced. It does not add new STT/TTS/LLM
provider validation, does not touch `Stage.STT_FINAL_TRANSCRIPT`/
`Stage.TTS_TTFB` (left as documented-but-unused `Stage` members — real
STT/TTS latency correctly lives in the transport-layer instrument, not
`LatencyTracker`, per this module's own long-standing "coarser sibling,
not a substitute" design, ADR 0010/0012), and does not change
`agents/graph.py`, `rag/`, `llm/`, `cache/`, or `tools/` at all.

## Verdict: kept

Meets the task's stated requirements: no blocking synchronous call found
anywhere on the critical path (verified by inspection and by the
async/`ainvoke` call chain already in place); RAG/LangGraph/cache/tools
tests proven isolated from LiveKit by both grep and a standalone test
run (352 passed); `stt_final_ms`/`router_ms`/`retrieval_ms`/
`llm_ttft_ms`/`tts_first_audio_ms`/`total_response_ms` now all genuinely
captured and logged in one structured line per turn, backed by a
zero-regression full suite (477 passed, 7 skipped, the prior 468
untouched) and a 150-turn simulated end-to-end run against the real
graph with 0/150 budget breaches.
