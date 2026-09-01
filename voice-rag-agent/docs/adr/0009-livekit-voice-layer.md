# 0009. LiveKit voice layer: `AgentSession` orchestration, decoupled from LangGraph

Date: 2026-08-25
Status: accepted

## Context

`ROADMAP.md` Phase 1 ("Core voice loop") has listed "LiveKit room join,
audio in/out, agent worker process" as unbuilt since Phase 0 — every
later phase (RAG, routing, caching, tools) was built *ahead* of it, the
same "build out of the numbered sequence" pattern ADR 0001 established
for RAG itself. This task (labeled "Phase 9" by the request that
started it) is not a new roadmap phase the way 6/7/8 were — it *is*
Phase 1's voice-transport item, done last instead of first. `ROADMAP.md`
gets both a Phase 9 section (matching this session's own naming, so a
future session can find it the way it finds 6/7/8) and Phase 1's
checkbox updated, cross-referencing each other, rather than silently
picking one.

`docs/development/voice_development.md` (Phase 0) sketched a design
against `livekit-agents` 0.x's API (`VoicePipelineAgent`, hand-rolled
interim/final STT filtering, hand-rolled barge-in cancellation) — written
before that API existed to inspect. Installing the actual current SDK
(1.7.0; the pin was `>=0.11,<1.0`) surfaced that this mental model is
outdated: 1.x's `Agent`/`AgentSession` framework already owns turn
detection, barge-in cancellation, and STT interim/final handling
internally. The real integration surface for a project like this one —
where generation is a custom LangGraph invocation, not a hosted model —
is implementing a custom `llm.LLM` plugin, not hand-rolling a session
loop. This ADR documents that correction the same way ADR 0002 corrected
an assumption about `asyncio.gather` concurrency: measured/inspected,
not guessed.

## Decision

### File structure — `src/voice_rag/voice/`

```
voice/
  config.py        # VoiceConfig (pydantic, from_env()) -- barge-in/endpointing tunables
  adapter.py         # LangGraphLLM/LangGraphLLMStream/run_turn() -- THE decoupling seam
  agent.py             # build_agent() -- the LiveKit Agent persona, wired to LangGraphLLM
  session.py            # VoiceSession (thin data holder) + build_agent_session()/register_event_handlers()
  metrics.py              # VoiceMetricsTracker -- turn latency from AgentSession's own state events
  entrypoint.py             # entrypoint(ctx) -- connection lifecycle for one call
  worker.py                  # main() -- the worker process entry point
```

`pipeline.py` (the Phase 0 `VoicePipeline` stub) is removed — nothing
imported it, and its single-class shape didn't map onto how
`Agent`/`AgentSession` actually decompose. `session.py`'s `VoiceSession`
dataclass survives, extended (`namespace`, `started_at`), still a thin
data holder per the original design guide's own instruction.

### The decoupling contract — one file is the seam, nothing else crosses it

`agents/graph.py` (and everything it calls: `rag/`, `cache/`, `tools/`,
`llm/`) has **zero** LiveKit awareness — this task's explicit "do not
rewrite the RAG or LangGraph architecture" constraint, satisfied by
construction, not by discipline alone. `voice/adapter.py` is the *only*
module in the codebase that imports both `livekit.agents` and
`voice_rag.agents.graph`; the dependency arrow points one way
(`voice/` → `agents/`, never back). Concretely:

- `run_turn(user_transcript, *, session_id, namespace=None)` — plain
  Python, no LiveKit types in its signature, calling
  `compile_graph().ainvoke(...)` exactly the way `tests/unit/test_graph.py`
  already does. This is what "recognized text" looks like once it's
  crossed from LiveKit into this codebase's own vocabulary.
- `LangGraphLLM(llm.LLM)` / `LangGraphLLMStream(llm.LLMStream)` — the
  LiveKit-facing half. `AgentSession(llm=LangGraphLLM(...))` treats this
  exactly like an Anthropic or OpenAI plugin; it has no idea `.chat()`
  is backed by a graph invocation instead of a hosted model's API.
  `_run()` extracts the last user message from LiveKit's `ChatContext`,
  calls `run_turn()`, and streams the buffered `response_text` back out
  as word-chunked `ChatChunk`s.

Deleting `voice/` entirely (or replacing LiveKit with a different
transport) would not require touching `agents/graph.py` at all — that's
the property this design optimizes for, verified by the fact that
`tests/unit/test_graph.py`'s 373 pre-existing tests needed zero changes
(see "Evaluation").

### `AgentSession` already handles barge-in — configuring it, not building it

Actually inspecting the installed SDK (not assumed from stale
documentation) found: `AgentSession`'s flat `allow_interruptions=`/
`min_interruption_duration=` kwargs are **deprecated** in 1.7.0 in favor
of `turn_handling=TurnHandlingOptions(...)` (confirmed by constructing a
session both ways and checking for the deprecation warning). `session.py:build_agent_session()`
maps `VoiceConfig` onto the current, non-deprecated shape:

```python
AgentSession(
    turn_handling={
        "turn_detection": config.turn_detection,  # "stt" | "vad" | "realtime_llm" | "manual"
        "interruption": {
            "enabled": config.interruptions_enabled,
            "mode": config.interruption_mode,  # "adaptive" | "vad" | None (auto)
            "min_duration": config.interruption_min_duration_seconds,
            "min_words": config.interruption_min_words,
            "discard_audio_if_uninterruptible": config.discard_audio_if_uninterruptible,
        },
        "endpointing": {"min_delay": ..., "max_delay": ...},
        "preemptive_generation": {"enabled": config.preemptive_generation_enabled},
    },
)
```

`VoiceConfig`'s numeric defaults (`interruption_min_duration_seconds=0.5`,
`endpointing_min_delay_seconds=0.5`/`max_delay=3.0`) mirror the SDK's own
documented defaults, not an arbitrary guess — this project has no real
call data yet to tune them, the same "reasoned, not load-tested" category
ADR 0005/0008 already flag for LLM TTFT and tool timeouts.
`interruptions_enabled=True` is the one deliberate posture decision made
here rather than inherited: a voice agent that can't be interrupted
fails "robust interruption handling" by construction.

### What "robust interruption handling" means for a custom LLM plugin

`AgentSession` cancels the in-flight `LLMStream` task on a genuine
barge-in — my job is making sure that cancellation actually reaches the
LangGraph turn, not silently orphaning it. `asyncio.CancelledError` has
been `BaseException`, not `Exception`, since Python 3.8; every one of
`agents/graph.py`'s existing fail-soft nodes (`router_node`/
`cache_lookup_node`/`retrieve_node`/`generate_node`/`tool_node`/
`cache_store_node`) catches `Exception`, never `BaseException` — so
cancellation propagates straight through `run_turn()` →
`graph.ainvoke()` and out of `LangGraphLLMStream._run()` without being
caught anywhere along the way. `adapter.py` deliberately adds no
try/except around this — the safety property is structural, and
`tests/unit/voice/test_adapter.py` proves it by actually cancelling a
task mid-flight through the real compiled graph (a real slow provider,
real `retrieve_node`/`generate_node`), not just asserting it in a
docstring.

### Lifecycle events → structured logging + latency metrics

`session.py:register_event_handlers()` wires five `AgentSession` events
(`agent_state_changed`, `user_state_changed`, `user_input_transcribed`,
`conversation_item_added`, `close`) to structured (key=value) log lines,
matching this codebase's existing convention exactly. `metrics.py:VoiceMetricsTracker`
turns `agent_state_changed`'s `thinking → speaking` transition into a
per-turn duration and logs a budget-breach warning — deliberately a
**coarser** instrument than `utils/latency.py:LatencyTracker`: nothing
at the transport layer has `LatencyTracker`'s precision yet, since no
real STT/TTS provider is wired (see "Limits") — `Stage.STT_FINAL_TRANSCRIPT`/
`Stage.TTS_TTFB` (defined since Phase 0, unused until a real provider
exists to measure) are *not* stood in for with a fabricated number here.

### Dependency resolution: `livekit-agents` forces `openai>=2.0`

Installing `livekit-agents` (previously never installed — `voice` was a
declared-but-unused extra since Phase 0) upgraded `openai` 1.109.1 →
2.54.0 as a transitive dependency: `livekit-agents` core hard-requires
`openai<3,>=2` (its bundled Realtime API plugin), directly conflicting
with this project's own `openai>=1.40,<2.0` pin in the `llm`/`rag`
extras. Resolved by bumping that pin to `>=2.0,<3.0` in both extras
(`pyproject.toml`) — verified, not assumed, source-compatible: this
project's only two call sites (`AsyncOpenAI().chat.completions.create`
in `llm/providers.py`, `.embeddings.create` in `rag/embeddings.py`) are
unchanged in openai 2.x, and the full existing test suite (373 tests,
unaffected by this task) still passes against the upgraded package.
`livekit-agents`' own pin corrected `>=0.11,<1.0` → `>=1.5,<2.0` to match
what's actually installed and tested.

## Evaluation

### Existing tests: completely unaffected

`pytest tests/` before this session's changes: 373 passed, 7 skipped.
After: **427 passed, 7 skipped** — the same 373 (RAG/LangGraph/cache/
tools/router/config/health), unchanged, plus 54 new (`tests/unit/voice/`).
Zero modifications to any file under `agents/`, `rag/`, `cache/`,
`tools/`, `llm/` — the task's explicit "ensure the existing LangGraph and
RAG tests are completely unaffected" requirement, verified by running
the full suite, not inferred from the decoupling design alone.

### New coverage — `tests/unit/voice/` (54 tests)

Against **real** `livekit-agents` SDK types (`AgentSession`,
`ChatContext`, `ChatChunk`, `LLMStream`, event classes) — no fake
stand-ins for the SDK itself, only its network boundary (`JobContext`'s
room connection, `AgentSession.start()`) is mocked, mirroring how
`tests/unit/llm/test_providers.py` uses the real `anthropic`/`openai`
packages and mocks only their client's network call:

- `test_adapter.py` (16): word-chunking, user-message extraction,
  `run_turn()` against the real graph (FAST/RAG/TOOL routes, namespace
  isolation), `LangGraphLLM.chat()` streaming for all three routes, and
  — the load-bearing tests — cancellation propagating out of the stream
  both with a mocked `run_turn` (isolates the adapter) and through the
  **real compiled graph** with a real slow provider (proves ADR 0006/
  0007/0008's `except Exception:` fail-soft nodes don't swallow
  `CancelledError` in practice, not just in theory), plus an unexpected-
  exception-is-not-swallowed test.
- `test_agent.py` (5), `test_config.py` (7), `test_metrics.py` (8),
  `test_session.py` (9), `test_entrypoint.py` (7), `test_worker.py` (1).
- `test_session.py`/`test_entrypoint.py` construct **real**
  `AgentSession`/`Agent` instances and drive them via the SDK's own
  `.emit()` test surface — registration is proven by observable
  behavior (tracker state, log lines), not by inspecting internal
  listener lists.

### Manual smoke test

`LangGraphLLM(session_id=...).chat(chat_ctx=...)` run against the real
compiled graph for all three routes (transcript in this session):
FAST → `"Hi there! How can I help you today?"`; RAG (unconfigured
retrieval) → the deterministic no-evidence refusal; TOOL
(`order_status`) → `"That order is currently shipped, with an estimated
arrival of 2026-08-28."` — confirms the adapter composes correctly with
every route the Fast Router (ADR 0006) can select, not just the trivial
one.

## Consequences

**Easier:**
- A real, tested `Agent`/`AgentSession` wiring exists; the remaining
  Phase 1 gap is provider plugins (STT/TTS/VAD), not orchestration
  structure.
- Barge-in safety is a proven property (a real cancellation test through
  the real graph), not a design intention documented in a docstring.
- Swapping or removing LiveKit doesn't touch `agents/graph.py` — verified
  by the zero-diff test run, not just claimed from the file layout.

**Harder / open:**
- **No STT/TTS/VAD provider is wired** — `agent.py:build_agent()`
  accepts `stt`/`tts`/`vad` as injectable `None`-default parameters,
  explicitly logged as unconfigured (mirrors `rag/retriever.py`'s
  "unconfigured retriever is a valid, logged state" contract), not
  silently absent. A caller cannot yet be heard or spoken to. Wiring
  real providers needs `livekit-plugins-deepgram`/`livekit-plugins-cartesia`
  (LiveKit's *plugin* packages) — **not** the `deepgram-sdk`/`cartesia`
  vendor SDKs `pyproject.toml`'s `voice` extra has listed since Phase 0,
  a gap this session's SDK inspection surfaced but did not fix (that
  code isn't being written yet, per "don't add a dependency before the
  code that needs it").
- **Response streaming is word-chunked from a fully-buffered string, not
  truly incremental** — inherits `generate_node`'s still-open ADR 0005
  limitation. The adapter's *interface* is real streaming (AgentSession/
  TTS see incremental chunks, can start speaking on the first one); the
  *underlying* generation is not yet token-by-token from this layer's
  point of view. Fixing this for real means reworking `generate_node` to
  hand `stream_response()` off directly (already tracked,
  `PROJECT_STATUS.md` "Next step" #10) — out of scope here per "do not
  rewrite the RAG or LangGraph architecture."
- **No real LiveKit server connection has ever been exercised** — every
  test mocks `JobContext`/`AgentSession.start()`. Same category of gap
  ADR 0005 flags for real LLM TTFT: this environment has never had real
  provider credentials (LiveKit, Deepgram, Cartesia, or a live SIP/web
  caller) to test against.
- **LiveKit's own function-calling surface (`tools` on `LLM.chat()`) is
  deliberately unused** — tool execution already happens *inside* the
  graph (ADR 0008), selected by the Fast Router before `LangGraphLLM` is
  ever reached on the TOOL route. Wiring LiveKit-level tool-calling on
  top would be a second, redundant selection mechanism.
- **`VoiceConfig`'s barge-in/endpointing numbers are reasoned from SDK
  defaults, not load-tested** — no real call traffic exists yet to tune
  `interruption_min_duration_seconds`/`endpointing_min_delay_seconds`/etc.
  empirically, the same gap ADR 0008 flags for tool timeout defaults.

## Limits

Foundation-phase scaffolding for the orchestration layer specifically —
the same honest framing `utils/latency.py`'s own module docstring has
carried since Phase 0 ("establishes the contract... the real STT/RAG/
LLM/TTS integrations will call into"). This ADR closes the orchestration
half of that contract (`AgentSession`, barge-in, the LangGraph adapter);
the provider half (real STT/TTS/VAD, a real LiveKit server round-trip)
remains open and is not overstated as done anywhere in this record.

## Verdict: kept

Meets the task's stated requirements: a real LiveKit agent entry point
and connection lifecycle (`entrypoint.py`/`worker.py`); a real
`AgentSession` with barge-in (`turn_handling`), VAD configuration
(injectable, unconfigured-but-explicit by default), and lifecycle events
wired to structured logging + latency metrics; a clean, one-directional
adapter seam (`adapter.py`) that is the *only* file crossing between
LiveKit and LangGraph, verified by a zero-diff, zero-regression run of
the full existing test suite (373 tests untouched) plus 54 new tests
against real SDK types, including a proof — not an assertion — that
barge-in cancellation reaches an in-flight LangGraph turn cleanly.
