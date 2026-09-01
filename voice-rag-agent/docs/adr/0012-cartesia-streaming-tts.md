# 0012. Cartesia streaming TTS: the Agent's voice

Date: 2026-08-26
Status: accepted

## Context

ADR 0010 gave the Agent its ears (Deepgram Nova-3 STT + Silero VAD),
closing two of ADR 0009's three "no STT/TTS/VAD provider wired" gaps and
leaving one explicitly open: `tts` still `None`, so a caller could be
heard but not spoken to. This task ("Phase 12") closes that last gap:
`cartesia.TTS()`, wired into `agent.py:build_agent()`'s pre-existing
`tts` injection point the same way STT/VAD were.

Installing `livekit-plugins-cartesia` (1.7.0, matching the other two
plugin pins) and inspecting its real `TTS.__init__` — not assumed from
the Phase 0 design doc, the same "measured, not guessed" method ADR
0009/0010 used — surfaced two real, unrelated findings, both fixed here:

1. **`pyproject.toml`'s `voice` extra still listed `cartesia`** (the
   vendor SDK), the same wrong-package-family gap ADR 0009 flagged for
   `deepgram-sdk` and ADR 0010 fixed there. It had never actually been
   installed in this environment either (`pip uninstall cartesia`
   reported nothing to remove) — confirming it was a declared-but-unused
   dependency the whole time, same as `deepgram-sdk` before it.
2. **`Settings.cartesia_model` defaulted to `"sonic-english"`** — not a
   valid value. The installed plugin's `TTSModels` literal is `"sonic" |
   "sonic-2" | "sonic-lite" | "sonic-preview" | "sonic-turbo" |
   "sonic-3"`; `"sonic-english"` is a stale Phase 0 guess (written before
   the plugin was ever installed, same category of error as the STT
   package-name gap) that would have failed against Cartesia's real API
   on the first real call. Corrected to `"sonic-3"` — also
   `cartesia.TTS.__init__`'s own default, confirmed by reading the
   installed source, not assumed.

## Decision

### `providers.py` gains a third pair: `build_tts()`/`get_tts()`

Same factory-plus-cache shape as `build_stt()`/`get_stt()` and
`build_vad()`/`get_vad()` (ADR 0010), which themselves mirror
`rag/retriever.py:build_retriever`/`get_retriever` — no new pattern
invented for this phase:

```python
def build_tts(settings=None) -> cartesia.TTS | None: ...
@lru_cache
def get_tts() -> cartesia.TTS | None: ...
```

`entrypoint.py` now calls `build_agent(..., stt=get_stt(), vad=get_vad(),
tts=get_tts())` — all three providers wired through the same call,
unchanged `build_agent()` signature. Like `build_stt()`, `build_tts()`
does a precondition check (`CARTESIA_API_KEY` set?) rather than a
`try`/`except`: `cartesia.TTS()` does no network I/O at construction —
inspected, not assumed — so the only realistic construction-time failure
is the missing-key `ValueError` the precondition check already prevents.
(`build_vad()`'s `try`/`except` stays specific to VAD: a local ONNX model
*load* is a different, genuinely environment-dependent failure mode.)

`voice` (from `settings.cartesia_voice_id`) is only passed when actually
configured, matching `build_stt()`'s "explicit only when set" posture for
`api_key` — an unset `CARTESIA_VOICE_ID` lets the SDK's own default voice
apply rather than this code guessing at one.

### The LLM → TTS pipe and barge-in cancellation: configured, not built

Per ADR 0009's own established principle — `AgentSession` already owns
turn detection, barge-in cancellation, and STT interim/final handling
internally; "you configure it, you don't rebuild it" — the same holds
for TTS, confirmed by inspecting `livekit-agents`' `voice/agent_activity.py`/
`voice/speech_handle.py` (1.7.0) rather than assumed:

- **LLM streaming → TTS is automatic.** Once `tts=` is set on the
  `Agent`, `AgentSession` pipes `LangGraphLLMStream`'s `ChatChunk`s into
  Cartesia synthesis itself — no code in this codebase changes.
  `voice/adapter.py` is untouched by this phase, by design: STT/VAD/TTS
  are all `Agent`-level configuration, the adapter seam is
  `AgentSession`-level (ADR 0009's decoupling contract), so wiring a
  third provider through `agent.py` doesn't touch it, the same property
  ADR 0010 already proved for STT/VAD.
- **Barge-in halts TTS audio, by the same mechanism that already
  cancelled the LLM stream.** `SpeechHandle.interrupt()` calls
  `self._cancel()`, cancelling the single generation task both the LLM
  stream *and* (once wired) TTS synthesis run under; `agent_activity.py`
  additionally calls `audio_output.clear_buffer()` on an interrupted
  handle — this is the literal "instantly halts the Cartesia stream"
  mechanism the task asked to verify. Both are read directly from the
  installed SDK source, not inferred from documentation.

This means the upstream half of "interruption halts TTS" — cancellation
reaching the in-flight LangGraph turn — is exactly what ADR 0009 already
proved and this phase re-proves with TTS now present on the same `Agent`
(`tests/unit/voice/test_agent.py::test_barge_in_cancellation_still_propagates_with_tts_configured`).
The downstream half — `audio_output.clear_buffer()` actually silencing a
real Cartesia audio stream mid-sentence — is entirely `AgentSession`-
internal machinery this codebase adds zero code to and cannot unit-test
without a real audio round-trip (see "Limits").

### TTS first-audio latency: a precise SDK signal, not a derived one

Unlike STT (ADR 0010's `on_user_input_transcribed()`, which derives a
duration from two wall-clock timestamps on two separate `AgentSession`
events because no more precise signal exists), TTS gets something better
for free: `AgentSession` itself measures `tts_node_ttfb` — *"time taken
for the `tts_node` to return the first chunk of audio"* — and attaches it
to each assistant `ChatMessage.metrics` (`llm.MetricsReport`, confirmed
by reading `generation.py`: `data.ttfb = time.perf_counter() - anchor`,
seconds). That message arrives through the `conversation_item_added`
event `session.py` already consumes (ADR 0009, for content logging).

`metrics.py:VoiceMetricsTracker` gains `on_conversation_item_added(item)`:
extracts `metrics.get("tts_node_ttfb")` from an assistant `ChatMessage`
(silently skipped for a user message, an `AgentHandoff`, or an assistant
turn with no TTS metric — e.g. FAST route with `tts=None` — not an
error), converts seconds → ms, logs `voice_tts_first_audio_ms`
(duration/budget/within_budget, the same shape `_record_turn`'s
`voice_turn_thinking_duration` and `on_user_input_transcribed`'s
`voice_stt_partial_to_final_ms` already use), and warns
(`voice_tts_latency_exceeded`) on a breach of `tts_budget_ms` (80.0,
matching `Stage.TTS_TTFB`'s budget — same "independent literal, not an
import of `Settings`" posture `stt_budget_ms`/`thinking_budget_ms`
already have). `tts_summary()` is the same `count`/`mean`/`p50`/`p95`/
`max` rollup `summary()`/`stt_summary()` already share via `_rollup()`.

`session.py`'s existing `_on_conversation_item_added` handler calls this
alongside — not instead of — its pre-existing `voice_conversation_item_added`
debug log line. Session-close and shutdown-summary log lines gain
`tts_p50_ms`/`tts_p95_ms`, alongside the pre-existing `thinking_*`/`stt_*`
fields.

### `pyproject.toml` / `Settings`

`cartesia` (vendor SDK, never installed) removed from the `voice` extra;
`livekit-plugins-cartesia>=1.5,<2.0` added, matching the other two plugin
pins. `Settings.cartesia_model` corrected `"sonic-english"` →
`"sonic-3"` (see "Context" above) — also updated in `.env.example` and
the `rag_eval` fixture doc that documents this project's own TTS config
for retrieval-eval purposes, so neither drifts from what the code
actually ships.

## Evaluation

- `pytest tests/` before this session: 453 passed, 7 skipped. After:
  **468 passed, 7 skipped** — the same 453 unchanged (the task's explicit
  "ensure all 453 existing tests still pass" requirement), plus **15
  new** across `test_providers.py`, `test_metrics.py`, `test_session.py`,
  `test_entrypoint.py`, `test_agent.py`. Zero modifications to any file
  under `agents/`, `rag/`, `cache/`, `tools/`, `llm/`, and — notably —
  zero modifications to `adapter.py`, confirming the "TTS is Agent-level
  config, the adapter seam doesn't move" claim above by a zero-diff run,
  not just by design.
- `ruff check`/`ruff format --check` on all new/changed files — clean.
  `mypy` still blocked by the same pre-existing numpy-stub mismatch
  predating this session (confirmed unrelated by scoping the run to just
  the touched files).
- **New coverage against real plugin/SDK types, network boundary
  mocked**: `test_providers.py` patches `cartesia.TTS` (the task's
  explicit "mock the Cartesia plugin interface" ask) to assert the exact
  config passed (`model="sonic-3"`, `api_key`, conditional `voice`), the
  unconfigured-returns-`None`-with-warning state, and the cached-singleton
  contract. `test_entrypoint.py` extends the existing STT/VAD wiring
  proof to include `get_tts()`. `test_agent.py` extends the existing
  LangGraph-handoff test to include a configured (mocked) TTS, and adds a
  dedicated cancellation test
  (`test_barge_in_cancellation_still_propagates_with_tts_configured`)
  proving `asyncio.CancelledError` still propagates cleanly out of an
  in-flight `LangGraphLLMStream` when the same `Agent` also has a TTS
  configured — the task's "confirm interruption/cancellation logic
  applies" ask, proven at the seam this codebase actually owns (see
  "Limits" for what a unit test at this altitude cannot prove).
  `test_metrics.py`/`test_session.py` cover `on_conversation_item_added()`/
  `tts_summary()` and their event wiring separately, the same split ADR
  0010 established for STT latency.
- **Manual verification**: reading the installed `livekit-agents`
  1.7.0 source directly — `speech_handle.py:SpeechHandle.interrupt()` →
  `_cancel()`; `agent_activity.py`'s `audio_output.clear_buffer()` call
  on an interrupted handle; `generation.py`'s `tts_node_ttfb` computed via
  `time.perf_counter() - anchor` — not inferred from documentation or
  assumed from the plugin's public API surface alone.

## Consequences

**Easier:**
- A caller can now be heard *and* spoken to — the voice loop's transport
  half (LiveKit + real STT/VAD/TTS, ADR 0009/0010/0012) is complete;
  remaining gaps are about real-provider validation and generation
  incrementality (see "Limits"/`PROJECT_STATUS.md`), not missing wiring.
- `providers.py` now has three symmetric provider pairs — a fourth
  (e.g. a different TTS/STT vendor, or a realtime multimodal model) has
  an established shape to copy, not a new pattern to invent.
- TTS latency is a *precise* number (SDK-measured `tts_node_ttfb`), not a
  derived/coarse one — a strictly better instrument than what ADR 0010
  had to build for STT (two wall-clock timestamps, no equivalent
  precise signal existed for that provider boundary).

**Harder / open:**
- **No real Cartesia API key has been available in this environment** —
  `build_tts()`'s configuration is verified against the real plugin's
  constructor signature (mocked call assertions), but no real streaming
  TTS session, and no real audio, has ever been exercised. Same category
  of gap ADR 0005 flags for LLM TTFT and ADR 0010 flags for Deepgram.
- **The "instantly halts the Cartesia stream" claim's downstream half is
  verified by source inspection, not a live audio test** — `interrupt()`
  → `_cancel()` → `audio_output.clear_buffer()` is real, read directly
  from the installed SDK, but nothing in this environment has ever
  produced actual Cartesia audio to interrupt mid-playback. The unit test
  this phase adds proves the upstream half (cancellation still reaches
  the LangGraph turn with TTS configured) exactly as precisely as ADR
  0009's own cancellation tests did without TTS; the downstream half is a
  property of `AgentSession` this codebase configures but does not (and
  should not) re-implement or re-test at the unit level.
- **Response generation is still not truly incremental** — unchanged from
  ADR 0005/0009: `generate_node` fully buffers before `voice/adapter.py`
  word-chunks it. TTS now receives that word-chunked stream (real
  incremental `ChatChunk`s from the adapter's point of view), but the
  underlying LLM generation this is chunking from is still not
  token-by-token. Fixing this is graph-side work (`PROJECT_STATUS.md`
  "Next step"), unrelated to this phase's TTS wiring.
- **No real LiveKit server connection has ever been exercised** —
  unchanged from ADR 0009/0010; still true here.
- **`Settings.cartesia_model`'s correction (`"sonic-english"` →
  `"sonic-3"`) is a measured fix for validity, not an empirically chosen
  best model** — `"sonic-3"` is simply the SDK's own current default;
  no comparison across the six valid `TTSModels` values (voice quality,
  latency, cost) has been made in this environment.

## Limits

Closes the last of ADR 0009's three "no STT/TTS/VAD provider wired" gaps.
Provider *wiring* and *configuration* are done and tested against real
plugin construction; real-provider *validation* (an actual Cartesia
API call, real audio, a real barge-in mid-playback) remains open, the
same "reasoned/configured, not load-tested against reality" category
every prior voice-layer ADR (0009/0010) already carries for its own
open items.

## Verdict: kept

Meets the task's stated requirements: `livekit-plugins-cartesia` added
to `pyproject.toml`, `cartesia` (vendor SDK) removed; `providers.py`
gains `build_tts()`/`get_tts()` following the established factory-plus-
cache pattern exactly; the Agent configured with `cartesia.TTS()` via
the same clean `stt`/`tts`/`vad` injection point STT/VAD already use, no
change to `build_agent()`'s signature or `adapter.py`; the LLM → TTS pipe
and barge-in cancellation confirmed, by SDK source inspection and a
dedicated cancellation test, to be `AgentSession`-internal machinery this
phase configures rather than rebuilds; TTS first-audio latency tracked
and logged per turn against the 80ms `Stage.TTS_TTFB` budget, using a
more precise SDK-native signal than STT's own equivalent instrument;
unit tests mocking the Cartesia plugin interface, as asked; and a
zero-regression full suite run (468 passed, 7 skipped, the prior 453
untouched, `adapter.py` untouched).
