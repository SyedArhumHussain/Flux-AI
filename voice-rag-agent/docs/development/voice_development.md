# Voice Layer Development Guide

Implementation guidance for `src/voice_rag/voice/` (LiveKit `Agent`/
`AgentSession` orchestration). Read `CLAUDE.md` rule 1 first — this
subsystem owns the transport-layer stages around the critical path (STT
finalization, TTS TTFB). Both are wired to real providers as of Phase
10/12 (see "What's real vs. not yet" below).

**Corrected 2026-08-25** (`docs/adr/0009-livekit-voice-layer.md`): the
original version of this guide (Phase 0) was written against
`livekit-agents` 0.x's API, before the package was ever installed —
hand-rolled interim/final STT filtering and hand-rolled barge-in
cancellation, because that was the shape of the *old* `VoicePipelineAgent`
API. The actual installed SDK (1.7.0) is structured differently: its
`Agent`/`AgentSession` framework already owns turn detection, barge-in
cancellation, and STT interim/final handling internally. You configure
it; you don't rebuild it. This guide now reflects the real API, verified
by installing and inspecting it, not assumed from memory or old docs.

## Components

### `voice/adapter.py` — the LangGraph integration seam

The **only** file that imports both `livekit.agents` and
`voice_rag.agents.graph`. `agents/graph.py` has zero LiveKit awareness —
see ADR 0009's "decoupling contract."

- `run_turn(user_transcript, *, session_id, namespace=None)` — plain
  Python, calls `compile_graph().ainvoke(...)`. This is the function to
  call (or read) if you want to understand "what does the voice layer
  actually hand to LangGraph," independent of any LiveKit machinery.
- `LangGraphLLM(llm.LLM)` — a custom LiveKit LLM plugin.
  `AgentSession(llm=LangGraphLLM(session_id=..., namespace=...))` is the
  entire integration point; `AgentSession` calls `.chat()` once per
  finalized user turn (interim-vs-final STT filtering already happened
  upstream, inside `AgentSession` itself — nothing to hand-roll here).
- `LangGraphLLMStream._run()` streams `run_turn()`'s buffered
  `response_text` back out as word-chunked `ChatChunk`s. This is an
  *interface* streaming shape (AgentSession/TTS receive real incremental
  chunks); the *underlying* generation is still fully buffered inside
  `generate_node` (ADR 0005's open limitation) — see "What's real vs.
  not yet" below.

**Barge-in**: don't add cancellation-handling code to `_run()`.
`asyncio.CancelledError` is `BaseException`, not `Exception` — none of
`agents/graph.py`'s `except Exception:` fail-soft nodes can accidentally
swallow it, so a task cancellation from `AgentSession` already propagates
cleanly through `run_turn()` and out. If you add a new node to the graph
that catches a *broader* exception type than `Exception` (there's no
reason to, but if you ever do), you'd break this property — don't.

### `voice/agent.py` — the `Agent` persona

`build_agent(session_id, namespace=None, stt=None, tts=None, vad=None)`
constructs the LiveKit `Agent` for one call, `llm` always set to
`LangGraphLLM`. `stt`/`tts`/`vad` are injectable and default to `None`
(unconfigured, explicitly logged) — see "What's real vs. not yet."

### `voice/session.py` — `AgentSession` construction + lifecycle events

`build_agent_session(config: VoiceConfig)` maps barge-in/endpointing
config onto `AgentSession(turn_handling={...})` — the current SDK API,
**not** the deprecated flat `allow_interruptions=`/
`min_interruption_duration=` kwargs (still accepted, but log a
deprecation warning; don't use them in new code).

`register_event_handlers(session, session_id, tracker=None)` wires
`AgentSession`'s events to structured logs + `metrics.py`. If you add a
new event handler, keep it a thin delegation (one line calling into
`tracker`/`logger`) — see the existing handlers for the pattern. This
keeps registration (easy to verify: "is the right event wired to the
right thing?") separate from handler logic (tested independently in
`metrics.py`'s own tests).

`VoiceSession` stays a thin per-call data holder — conversational state
belongs in `AgentState` (`agents/state.py`), not here.

### `voice/config.py` — `VoiceConfig`

Barge-in/endpointing/turn-detection tunables, `from_env()` (mirrors
`cache/config.py:CacheConfig`). Defaults mirror the SDK's own documented
defaults (`InterruptionOptions`/`EndpointingOptions` docstrings) — there
is no real call traffic yet to tune these empirically. If you're
changing a default because you have real call data, say so in the
commit message and update ADR 0009's "Limits."

Phase 10 (`docs/adr/0010-deepgram-stt-silero-vad.md`) added `vad_*`
fields (Silero's own tunables) and lowered `endpointing_min_delay_seconds`
0.5s -> 0.3s, both directed toward lower turn-detection latency — still
"reasoned, not load-tested," same category as everything else here.

### `voice/providers.py` — real STT/VAD/TTS construction (Phase 10/12)

`build_stt()`/`get_stt()` (Deepgram Nova-3), `build_vad()`/`get_vad()`
(Silero), and `build_tts()`/`get_tts()` (Cartesia Sonic) — mirrors
`rag/retriever.py`'s `build_retriever`/`get_retriever` factory-plus-cache
pair, three times over. All three stay `None`-able (explicitly logged)
rather than crashing `entrypoint()` when unconfigured/failed — the same
contract `build_agent()`'s own `stt`/`tts`/`vad` parameters already
established. `entrypoint.py` calls all three and passes the results
straight into `build_agent(stt=..., vad=..., tts=...)`. See
`docs/adr/0010-deepgram-stt-silero-vad.md`/
`docs/adr/0012-cartesia-streaming-tts.md`.

### `voice/entrypoint.py` / `voice/worker.py` — connection lifecycle

`entrypoint(ctx: JobContext)` is what `WorkerOptions(entrypoint_fnc=...)`
(`worker.py:main()`) points at — LiveKit's worker process calls it once
per job (one job = one room = one call). Connect → build session →
register event handlers → wait for a participant → start the session →
register a shutdown callback that logs a final summary even on an
abnormal disconnect.

Runs as a separate process from the FastAPI HTTP process (`main.py`):
the HTTP process issues room tokens and handles webhooks; the worker
joins rooms and runs the audio pipeline. Run locally:

```bash
python -m voice_rag.voice.worker dev       # connects to a real LiveKit server
python -m voice_rag.voice.worker console   # local-terminal smoke test, once real provider keys exist
```

### `voice/metrics.py` — turn latency from session-level events

`VoiceMetricsTracker` turns `agent_state_changed`'s `thinking → speaking`
transition into a per-turn duration, logged structurally with a budget-
breach warning — deliberately **coarser** than
`utils/latency.py:LatencyTracker` (see ADR 0009: nothing at the
transport layer has `LatencyTracker`'s precision without a real STT/TTS
provider to time against). Don't wire `Stage.STT_FINAL_TRANSCRIPT`/
`Stage.TTS_TTFB` to a fabricated number here — leave them for whatever
real provider integration lands next, so they measure something real
when they're finally used.

**Phase 10** (ADR 0010) did that for the STT half: with a real Deepgram
STT wired, `on_user_input_transcribed(is_final)`/`stt_summary()` track
real first-partial → final-transcript latency from `user_input_transcribed`
events, logged/budget-checked the same way `_record_turn()`'s thinking
duration already is. Still transport-layer-coarse (wall-clock between two
`AgentSession` events, not Deepgram's own internal timing).

**Phase 12** (ADR 0012) did the TTS half — with a *better* signal than
STT got: `AgentSession` itself measures `tts_node_ttfb` and attaches it
to each assistant `ChatMessage.metrics`, delivered via the pre-existing
`conversation_item_added` event. `on_conversation_item_added(item)`/
`tts_summary()` read that directly — a precise SDK-native number, not a
derived wall-clock-gap the way STT's tracking has to be. Neither is a
substitute for `LatencyTracker`'s in-graph `Stage.STT_FINAL_TRANSCRIPT`/
`Stage.TTS_TTFB` instruments, which still measure nothing (no real
provider *call* has been made in this environment yet — wiring and
measurement are different gaps, and only the first is closed).

## What's real vs. not yet

**Real**: connection lifecycle, `AgentSession` construction (barge-in/
endpointing/turn-detection config), the LangGraph adapter (all three
routes — FAST/RAG/TOOL — stream correctly), lifecycle-event structured
logging + turn-latency metrics, barge-in cancellation safety (tested
against the real graph, not just asserted, including with TTS configured
on the same `Agent` as of Phase 12), and real Deepgram Nova-3 STT +
Silero VAD (Phase 10) + Cartesia Sonic TTS (Phase 12), all wired by
default in `entrypoint.py`, with real per-turn STT and TTS latency
tracked and logged.

**Not yet** (see ADR 0009/0010/0012 "Limits" for the full list):
- **No real Deepgram/Cartesia API key or network round-trip has been
  exercised.** `providers.py:build_stt()`/`build_tts()`'s configuration
  is verified against each real plugin's constructor signature, not a
  live streaming session — same for the "TTS audio actually halts on a
  barge-in" claim (ADR 0012): proven by reading the installed SDK
  source, not by a live audio test.
- **Response streaming is word-chunked from a fully-buffered string**,
  not truly incremental at the LLM-token level — inherits `generate_node`'s
  open ADR 0005 limitation. Fixing this needs `generate_node` reworked to
  hand `stream_response()` off directly (`PROJECT_STATUS.md` "Next
  step"), which is graph-side work, out of scope for `voice/` alone.
- **No real LiveKit server connection has ever been exercised.** Every
  test mocks `JobContext`/`AgentSession.start()`.

## Anti-patterns to avoid

- Re-implementing interim/final STT filtering, or barge-in cancellation,
  by hand — `AgentSession` already does both; if it looks like you need
  to hand-roll either, you're probably fighting the SDK, not using it.
- Adding a broad `except Exception:` (or, worse, bare `except:`) around
  `LangGraphLLMStream._run()`'s call into `run_turn()` — that's exactly
  what would break barge-in cancellation propagation (see `adapter.py`'s
  docstring).
- Using `AgentSession`'s deprecated flat interruption kwargs
  (`allow_interruptions=`, `min_interruption_duration=`, ...) instead of
  `turn_handling=TurnHandlingOptions(...)`.
- Wiring LiveKit's own `tools=` function-calling surface on
  `LLM.chat()` — tool execution already happens inside the graph (ADR
  0008), selected by the Fast Router before `LangGraphLLM` is reached.
