# 0010. Deepgram Nova-3 streaming STT + Silero VAD: the Agent's "ears"

Date: 2026-08-26
Status: accepted

## Context

ADR 0009 built a real `Agent`/`AgentSession` orchestration layer and
proved the LangGraph adapter seam (`voice/adapter.py`) end to end, but
left `stt`/`tts`/`vad` all `None` — a real caller could connect to a real
room and be greeted by nothing, because nothing could hear them. That ADR
flagged the gap explicitly (its "Limits"/"Consequences" sections) and
named the fix: `livekit-plugins-deepgram`/`livekit-plugins-silero`, the
LiveKit *plugin* packages — not `deepgram-sdk`, the vendor SDK
`pyproject.toml`'s `voice` extra had listed since Phase 0, a different
package family entirely (confirmed, not assumed, by installing both
1.7.0 plugin packages against the already-pinned `livekit-agents` 1.7.0
and inspecting their real constructor signatures — the same
"measured, not guessed" method ADR 0009 used for `AgentSession` itself).

This task ("Phase 10") closes that specific gap: STT (Deepgram Nova-3)
and VAD (Silero), wired into `agent.py:build_agent()`'s existing
`stt`/`vad` injection points. TTS (Cartesia) stays open — same
wrong-package-family gap, deliberately left for a following phase, not
silently bundled in here.

## Decision

### New file: `voice/providers.py` — the plugin-construction seam

Mirrors `rag/retriever.py`'s `build_retriever`/`get_retriever`
factory-plus-cache pair, applied to both providers:

```python
def build_stt(settings=None) -> deepgram.STT | None: ...
@lru_cache
def get_stt() -> deepgram.STT | None: ...

def build_vad(config=None) -> silero.VAD | None: ...
@lru_cache
def get_vad() -> silero.VAD | None: ...
```

`entrypoint.py` now calls `build_agent(..., stt=get_stt(), vad=get_vad())`
instead of leaving them at their `None` default. `get_stt()`/`get_vad()`
are process-wide singletons — constructed once per worker process and
reused across every call it handles, matching LiveKit's own plugin
contract: an `STT`/`VAD` instance is a stateless factory that opens a
fresh per-connection stream/inference session each time `AgentSession`
needs one, not a per-call object. `agent.py:build_agent()`'s own
signature and its existing `None`-is-a-valid-state warnings are
**unchanged** — `providers.py` is additive, not a rewrite of that
contract.

### Unconfigured stays a valid, logged state — not a crash

`build_stt()` returns `None` (with a warning) when `DEEPGRAM_API_KEY`
isn't set, rather than letting `deepgram.STT()`'s own `ValueError`
propagate out of `entrypoint()`. This is the same contract
`rag/retriever.py:build_retriever` established for an unset
`RAG_DOCS_DIR`/`RAG_INDEX_PATH`, and the same contract `agent.py:
build_agent()` already applies to its own `stt=None` parameter — a call
with no Deepgram credentials configured stays speechless (unchanged from
before this phase) instead of crashing the whole connection lifecycle.
`build_vad()` applies the same posture for a different failure mode:
Silero needs no API key (a local ONNX model, bundled with
`livekit-plugins-silero`, confirmed to load offline in ~36ms with no
network call), so it only returns `None` if the model genuinely fails to
load — caught, logged, and degraded rather than crashing.

### Low-latency turn detection: STT + VAD configuration, both explicit

Per the task's explicit "favor low-latency turn detection" requirement,
three knobs were tuned, each named and justified individually rather than
blanket-lowering every default in the file:

| Knob | Was | Now | Why |
|---|---|---|---|
| `deepgram.STT(endpointing_ms=...)` | SDK default 25ms (implicit) | 25ms (explicit) | Already Deepgram's own low-latency default — made an explicit, named constant (`providers.py:_DEEPGRAM_ENDPOINTING_MS`) rather than an unstated inherited value, the same "explicit over inherited" posture ADR 0009 took for `interruptions_enabled=True`. |
| `VoiceConfig.vad_min_silence_duration_seconds` | n/a (field didn't exist) | 0.35s (Silero default: 0.55s) | The main VAD-side lever for turn-end latency: shorter post-speech silence before VAD declares the turn over. Traded-off cost: a higher chance of a false "speech ended" during a natural mid-sentence pause — no real call data yet to load-test that trade-off, the same "reasoned, not load-tested" category ADR 0005/0008/0009 already flag for LLM TTFT, tool timeouts, and barge-in defaults. |
| `VoiceConfig.endpointing_min_delay_seconds` | 0.5s | 0.3s | `AgentSession`'s own endpointing floor — directly shortens the caller-perceived wait between finishing a sentence and the agent responding, a direct move toward the project's sub-500ms TTFA target now that a real STT/VAD pair exists to make a shorter wait meaningful. |

Two knobs were deliberately **not** changed, to avoid the "re-tune
everything because we can" trap the project's own ADRs (0006's FALLBACK
list, 0007's L3 threshold) already warn against:

- `VoiceConfig.turn_detection` stays `"stt"`, not `"vad"`. Deepgram's own
  finality signal (words + punctuation + Deepgram's own endpointing) is a
  more accurate turn-end signal than audio-only silence detection, per
  LiveKit's own architecture — VAD is still required and still used
  (speech-start detection, interruption/barge-in gating) even when it
  isn't the primary turn-detection strategy.
- `vad_activation_threshold` (speech-probability sensitivity) and
  `vad_prefix_padding_duration_seconds` (audio kept before a detected
  speech onset) both stay at Silero's own defaults — neither has a
  directed reason tied to *turn-end* latency, unlike
  `min_silence_duration_seconds` above.

### STT latency telemetry: first partial → final, from real events

`voice/metrics.py:VoiceMetricsTracker` gains
`on_user_input_transcribed(is_final: bool)`, registered in
`session.py:register_event_handlers()`'s existing
`user_input_transcribed` handler *alongside* (not replacing) its
pre-existing transcript-content logging:

- The first interim (`is_final=False`) event since the last final one
  starts a clock (`voice_stt_first_partial`, logged).
- The next final (`is_final=True`) event stops it, logs
  `voice_stt_partial_to_final_ms` (duration/budget/within_budget, the
  same shape `_record_turn`'s existing `voice_turn_thinking_duration`
  line already uses), and warns (`voice_stt_latency_exceeded`) on a
  breach.
- `stt_summary()` — a `count`/`mean`/`p50`/`p95`/`max` rollup, identical
  in shape to the pre-existing `summary()` (both now share one `_rollup()`
  helper, factored out rather than duplicated) — is logged into the
  session-close and shutdown-callback summary lines (`stt_p50_ms`/
  `stt_p95_ms`), alongside the existing `thinking_p50_ms`/`thinking_p95_ms`.

This closes part of a gap ADR 0009 named explicitly: before this phase,
"nothing at the transport layer has `LatencyTracker`'s precision... since
no real STT/TTS provider is wired." With a real Deepgram STT now in the
loop, `user_input_transcribed`'s interim/final events are real signals,
not a simulated or absent one — `stt_budget_ms` (default 150.0, the same
number as `Stage.STT_FINAL_TRANSCRIPT`'s budget) stays an independent
literal in `metrics.py`, not an import of `Settings`, the same
independence `thinking_budget_ms` already has from `Stage.LLM_TTFT` (this
module stays constructible/testable without the config stack — an
established pattern, not a new one). This is still a **transport-layer**
measurement (wall-clock time between two `AgentSession` events), not
Deepgram's own internal processing time — `utils/latency.py:LatencyTracker`/
`Stage.STT_FINAL_TRANSCRIPT` remain the in-graph, precise instrument;
nothing here is claimed to replace them.

### The LangGraph handoff is unchanged, by construction

STT/VAD are `Agent`-level configuration (`agent.py:build_agent()`'s
`stt=`/`vad=` parameters); the LangGraph seam is `AgentSession`-level
(`llm=LangGraphLLM(...)`, unconditionally set regardless of STT/VAD
configuration, since ADR 0009). Wiring real STT/VAD touches neither
`adapter.py` nor the compiled graph — `AgentSession` still calls
`LangGraphLLM.chat()` exactly once per finalized turn, the same contract
ADR 0009 established. `tests/unit/voice/test_agent.py`'s new handoff test
proves this directly: an `Agent` built with mocked (non-`None`) STT/VAD
still streams a real graph response through `agent.llm.chat()` unchanged.

### `pyproject.toml`

`deepgram-sdk` removed from the `voice` extra (the wrong package family,
per ADR 0009's own finding); `livekit-plugins-deepgram>=1.5,<2.0` and
`livekit-plugins-silero>=1.5,<2.0` added, pinned to match the
already-installed/tested `livekit-agents` 1.7.0 the same way that pin was
chosen. `cartesia` (the TTS vendor SDK, same wrong-family gap) is left
untouched — not this phase's job.

## Evaluation

- `pytest tests/` before this session: 427 passed, 7 skipped (ADR 0009's
  count). After: **453 passed, 7 skipped** — the same 427 unchanged, plus **26 new**
  (`tests/unit/voice/test_providers.py` new; additions to
  `test_config.py`, `test_metrics.py`, `test_session.py`,
  `test_entrypoint.py`, `test_agent.py`). Zero modifications to any file
  under `agents/`, `rag/`, `cache/`, `tools/`, `llm/` — same
  decoupling-contract invariant ADR 0009 verified, still holding.
- `ruff check`/`ruff format --check` on all new/changed files — clean.
  `mypy` still blocked by the same pre-existing numpy-stub
  (`Type statement is only supported in Python 3.12 and greater`)
  mismatch predating this session, confirmed unrelated by scoping the
  run to just the touched files (the error originates inside
  `numpy/__init__.pyi`, not any file this phase changed).
- **New coverage against real plugin/SDK types, network boundary
  mocked**: `test_providers.py` patches `deepgram.STT`/`silero.VAD.load`
  (the task's explicit "mock the Deepgram and Silero plugin interfaces"
  ask) to assert the exact config this project passes them (model,
  language, api_key, `endpointing_ms=25`, `interim_results=True`,
  `min_silence_duration=0.35`, ...), plus one test against the **real**
  `silero.VAD.load()` (no network/credentials needed) proving the config
  fields are actually valid SDK kwargs, not just whatever a `MagicMock`
  accepts. `test_entrypoint.py` proves `entrypoint()` wires
  `get_stt()`/`get_vad()`'s results into the `Agent` it starts, with
  `llm` still `LangGraphLLM`. `test_agent.py` proves a final transcript
  still reaches the real compiled graph through `agent.llm.chat()` when
  STT/VAD are configured (not `None`), directly exercising the "LangGraph
  handoff" the task asked to confirm. `test_metrics.py`/`test_session.py`
  cover the STT-latency tracker's logic and its event wiring separately
  (the same split ADR 0009 already established for `agent_state_changed`/
  `VoiceMetricsTracker`).
- **Manual verification**: `silero.VAD.load()` invoked directly in this
  environment (no mocking) — loads in ~36ms, fully offline, no network
  call, confirming the "Silero needs no credentials" claim above is
  measured, not assumed.

## Consequences

**Easier:**
- A caller's speech can now actually be transcribed and gated by VAD —
  the remaining Phase 1 gap is TTS only (the agent still can't speak
  back), not "the whole voice loop is unwired."
- STT latency (first partial → final) is now a real, logged,
  budget-checked number per turn, not an unmeasurable gap — closing part
  of ADR 0009's own flagged limitation.
- `providers.py` establishes the same factory-plus-cache pattern a
  following TTS phase can copy directly (`build_tts()`/`get_tts()`),
  rather than inventing a new shape.

**Harder / open:**
- **TTS is still unwired** — `agent.py:build_agent()`'s `tts` parameter
  stays `None`, still logged as unconfigured. A caller can now be heard,
  not yet spoken to. Needs `livekit-plugins-cartesia` (same
  wrong-package-family fix this phase applied to STT/VAD), deliberately
  out of scope here.
- **No real Deepgram API key has been available in this environment** —
  `build_stt()`'s configuration is verified against the real plugin's
  constructor signature (mocked call assertions + the real
  `silero.VAD.load()` test), but no real streaming STT session has ever
  been exercised end-to-end against Deepgram's actual service. Same
  category of gap ADR 0005 flags for real LLM TTFT and ADR 0009 flags for
  a real LiveKit server round-trip.
- **VAD/endpointing tuning is reasoned from SDK docs, not load-tested**
  — `vad_min_silence_duration_seconds=0.35`/`endpointing_min_delay_seconds=0.3`
  are directed, justified moves toward lower latency, not numbers
  validated against real call recordings (there are none yet). The same
  "reasoned, not load-tested" caveat every other tunable in this project
  carries (ADR 0005/0008/0009).
- **STT latency telemetry is transport-layer-coarse** — measures
  wall-clock time between two `AgentSession` events
  (`user_input_transcribed` interim → final), not Deepgram's own internal
  network/processing latency breakdown. A real Deepgram session, once
  available, may reveal a different bottleneck than what
  `stt_summary()` alone can show.
- **No real LiveKit server connection has ever been exercised** —
  unchanged from ADR 0009; still true here.

## Limits

Closes the STT/VAD half of ADR 0009's "no STT/TTS/VAD provider is wired"
gap. TTS remains open, and every "reasoned, not load-tested" caveat ADR
0009 already carried for `VoiceConfig`'s barge-in/endpointing defaults
now extends to the new `vad_*` fields too — this phase adds real
provider *wiring* and *configuration*, not real-call-validated *tuning*.

## Verdict: kept

Meets the task's stated requirements: `deepgram-sdk` removed and
`livekit-plugins-deepgram`/`livekit-plugins-silero` added to
`pyproject.toml`; the `Agent` configured with `deepgram.STT(model=
"nova-3")` and `silero.VAD.load()` via a new `providers.py` seam that
preserves `agent.py:build_agent()`'s existing injectable-`None` contract;
VAD/endpointing configuration explicitly tuned toward low-latency turn
detection, each change named and justified individually; STT latency
(first partial → final transcript) tracked and logged per turn against a
budget, with a breach warning; the final transcript's handoff to the
LangGraph `LLM` adapter proven unchanged and still real, via a dedicated
test — plus a zero-regression full suite run (453 passed, 7 skipped,
the prior 427 untouched) and unit tests mocking both plugin interfaces,
as asked.
