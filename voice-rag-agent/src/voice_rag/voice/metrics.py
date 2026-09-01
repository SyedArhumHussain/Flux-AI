"""Latency metrics for the voice event loop — the task's "structured
logging and latency metrics tracking for the voice event loop" ask.

Deliberately a **different, coarser** instrument than
`utils/latency.py:LatencyTracker`: `LatencyTracker` measures precise,
in-graph stage boundaries (`Stage.RETRIEVAL`, `Stage.LLM_TTFT`, ...)
because `agents/graph.py`'s nodes can time their own work directly.
Nothing at the transport layer had that visibility before Phase 10 — no
real STT provider was wired (ADR 0009 "Limits"), so the only turn-latency
signal observable here was `AgentSession`'s own `agent_state_changed`
events (`initializing -> idle -> listening -> thinking -> speaking`).
This module turns those events into one number per turn — "thinking"
duration, roughly the transport-layer analog of `Stage.LLM_TTFT` plus
the LangGraph adapter's own overhead — and logs it structurely, the same
key=value convention every other stage in this codebase uses. It is not
a substitute for `LatencyTracker`'s in-graph measurements (both are
recorded; see `adapter.py:LangGraphLLMStream._run()`'s own log line for
the precise, graph-side number).

**Phase 10** (`docs/adr/0010-deepgram-stt-silero-vad.md`) wires a real
STT provider (Deepgram Nova-3, `voice/providers.py`), which closes part
of the gap above: `AgentSession`'s `user_input_transcribed` events now
carry a real first-partial-transcript timestamp and a real
final-transcript timestamp per turn, not a simulated or absent signal.
`on_user_input_transcribed()`/`stt_summary()` below track that —
still transport-layer-coarse (this measures wall-clock time between two
`AgentSession` events, not Deepgram's own internal processing time), but
now a real number instead of an unmeasurable gap. `Stage.STT_FINAL_TRANSCRIPT`
(`utils/latency.py`, 150ms budget) is still not fabricated a value here;
`stt_budget_ms` below is this module's own independent copy of that same
number (same "coarser sibling, not a substitute" relationship
`thinking_budget_ms` already has with `Stage.LLM_TTFT`).

**Phase 12** (`docs/adr/0012-cartesia-streaming-tts.md`) does the same
for TTS, but via a *precise* signal instead of a derived one:
`AgentSession` itself measures `tts_node_ttfb` — "time taken for the
`tts_node` to return the first chunk of audio" — and attaches it to each
assistant `ChatMessage.metrics` (`livekit.agents.llm.MetricsReport`),
delivered through the pre-existing `conversation_item_added` event this
module already consumed for content logging (ADR 0009). This is *not*
transport-layer-coarse the way `stt_summary()`/`summary()` are — it's the
SDK's own precise instrumentation of the real Cartesia TTS call, read
straight off the event rather than derived from two wall-clock
timestamps on this module's side. `on_conversation_item_added()`/
`tts_summary()` below expose it against `tts_budget_ms` (80ms, matching
`Stage.TTS_TTFB`'s budget the same "independent literal" way
`stt_budget_ms` matches `Stage.STT_FINAL_TRANSCRIPT`'s).

**Phase 13** (`docs/adr/0013-voice-rag-integration-verification.md`)
closes the last gap: until now, `utils/latency.py:LatencyTracker`'s
in-graph numbers (`router`/`cache_lookup`/`retrieval`/`llm_ttft`) and
this module's transport-layer STT/TTS numbers were two disconnected
instruments — nothing ever consolidated them into one per-turn total, and
`Stage.STT_FINAL_TRANSCRIPT`/`Stage.TTS_TTFB` were declared in the `Stage`
enum but never actually measured anywhere (real STT/TTS latency only ever
went through *this* module, not `LatencyTracker`). `record_graph_latency()`
receives the graph's own `state["latency_ms"]` dict (via
`adapter.py:LangGraphLLMStream._run()`, right after `run_turn()` returns)
and holds it until the *next* `conversation_item_added` event delivers
that same turn's TTS number, at which point `on_conversation_item_added()`
logs one consolidated `voice_turn_latency_summary` line — stt_final_ms,
router_ms, retrieval_ms, llm_ttft_ms, tts_first_audio_ms, and
total_response_ms — and `total_response_summary()` exposes the p50/p95/max
rollup, same shape as `summary()`/`stt_summary()`/`tts_summary()`. This
correlation is a same-session, one-turn-at-a-time assumption (the most
recent STT latency belongs to the transcript that triggered the graph
call whose result is pending) — the same assumption
`_stt_partial_started_at` already relies on being single-valued, not a
new one introduced here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from voice_rag.utils.logging import get_logger

logger = get_logger(__name__)

# AgentStateChangedEvent.new_state is one of these five values (SDK 1.7.0)
# -- see livekit.agents.voice.events.AgentStateChangedEvent.
_AgentState = str


@dataclass
class VoiceTurnMetrics:
    """One turn's measured state-transition timestamps
    (`time.monotonic()`), plus the durations derived from them."""

    session_id: str
    thinking_started_at: float | None = None
    speaking_started_at: float | None = None
    thinking_duration_ms: float | None = None

    def is_complete(self) -> bool:
        return self.thinking_duration_ms is not None


@dataclass
class VoiceMetricsTracker:
    """Tracks `agent_state_changed`/`user_state_changed` transitions for
    one session and logs a structured summary per turn. Register via
    `session.py:register_event_handlers()` — this class itself doesn't
    touch `AgentSession`, so it's testable by calling
    `on_agent_state_changed`/`on_user_state_changed` directly with fake
    events (`tests/unit/voice/test_metrics.py`).
    """

    session_id: str
    thinking_budget_ms: float = 2000.0
    # Same number as `Stage.STT_FINAL_TRANSCRIPT`'s budget
    # (`configs/latency_budgets.yaml`/`Settings.latency_budgets`) — kept as
    # an independent literal default here rather than importing `Settings`,
    # the same independence `thinking_budget_ms` above already has from
    # `Stage.LLM_TTFT`'s budget (this module stays constructible/testable
    # without the config stack).
    stt_budget_ms: float = 150.0
    # Same number as `Stage.TTS_TTFB`'s budget -- same independent-literal
    # reasoning as `stt_budget_ms` above.
    tts_budget_ms: float = 80.0
    # Same number as `configs/latency_budgets.yaml`'s `total_ttfa_target` /
    # `Settings.latency_budgets.total_ttfa_ms` -- same independent-literal
    # reasoning as `stt_budget_ms`/`tts_budget_ms` above.
    total_response_budget_ms: float = 500.0
    _current_turn: VoiceTurnMetrics | None = field(default=None, repr=False)
    _completed_turns: list[VoiceTurnMetrics] = field(default_factory=list, repr=False)
    _stt_partial_started_at: float | None = field(default=None, repr=False)
    _stt_latencies_ms: list[float] = field(default_factory=list, repr=False)
    _tts_latencies_ms: list[float] = field(default_factory=list, repr=False)
    # Set by `record_graph_latency()` (called from
    # `adapter.py:LangGraphLLMStream._run()` right after `run_turn()`
    # returns) and consumed by the next `on_conversation_item_added()`
    # that carries a real `tts_node_ttfb` -- see module docstring "Phase
    # 13". `None` between turns / when nothing is pending.
    _pending_graph_latency_ms: dict[str, float] | None = field(default=None, repr=False)
    _total_response_latencies_ms: list[float] = field(default_factory=list, repr=False)

    def on_agent_state_changed(self, old_state: str, new_state: str) -> None:
        now = time.monotonic()
        logger.info(
            "voice_agent_state_changed session_id=%s old_state=%s new_state=%s",
            self.session_id,
            old_state,
            new_state,
        )
        if new_state == "thinking":
            self._current_turn = VoiceTurnMetrics(
                session_id=self.session_id, thinking_started_at=now
            )
        elif new_state == "speaking" and self._current_turn is not None:
            turn = self._current_turn
            if turn.thinking_started_at is not None and turn.speaking_started_at is None:
                turn.speaking_started_at = now
                turn.thinking_duration_ms = (now - turn.thinking_started_at) * 1000
                self._record_turn(turn)

    def on_user_state_changed(self, old_state: str, new_state: str) -> None:
        logger.info(
            "voice_user_state_changed session_id=%s old_state=%s new_state=%s",
            self.session_id,
            old_state,
            new_state,
        )
        if new_state == "speaking" and self._current_turn is not None:
            # The caller started talking again before the agent finished
            # its own turn -- almost certainly a barge-in. Not an error;
            # logged so barge-in frequency is observable without needing
            # to grep raw AgentSession event logs.
            logger.info(
                "voice_possible_barge_in session_id=%s",
                self.session_id,
            )

    def on_user_input_transcribed(self, *, is_final: bool) -> None:
        """STT latency, from `AgentSession`'s `user_input_transcribed`
        events (Phase 10, ADR 0010) — the transport-layer analog of
        `Stage.STT_FINAL_TRANSCRIPT`. `session.py:register_event_handlers()`
        calls this alongside (not instead of) its own existing
        `voice_user_transcript_final`/`_interim` log lines — this method
        owns *latency* tracking only, not the transcript-content logging
        that already lived in `session.py` before this phase.

        Tracks first-partial -> final per turn: the first interim
        (`is_final=False`) event since the last final one starts the
        clock; the next final (`is_final=True`) event stops it and logs
        the duration against `stt_budget_ms`, mirroring `_record_turn`'s
        within/exceeded-budget logging shape exactly.
        """
        now = time.monotonic()
        if not is_final:
            if self._stt_partial_started_at is None:
                self._stt_partial_started_at = now
                logger.info("voice_stt_first_partial session_id=%s", self.session_id)
            return

        if self._stt_partial_started_at is None:
            # A final transcript with no interim result seen first -- not
            # an error (some STT configs/short utterances can skip
            # straight to final), just nothing to measure a duration from.
            logger.debug("voice_stt_final_without_partial session_id=%s", self.session_id)
            return

        duration_ms = (now - self._stt_partial_started_at) * 1000
        within_budget = duration_ms <= self.stt_budget_ms
        self._stt_latencies_ms.append(duration_ms)
        self._stt_partial_started_at = None
        logger.info(
            "voice_stt_partial_to_final_ms session_id=%s duration_ms=%.1f "
            "budget_ms=%.1f within_budget=%s",
            self.session_id,
            duration_ms,
            self.stt_budget_ms,
            within_budget,
        )
        if not within_budget:
            logger.warning(
                "voice_stt_latency_exceeded session_id=%s duration_ms=%.1f budget_ms=%.1f",
                self.session_id,
                duration_ms,
                self.stt_budget_ms,
            )

    def record_graph_latency(self, latency_ms: dict[str, float]) -> None:
        """Stash one turn's `AgentState["latency_ms"]` dict (`router`,
        `cache_lookup`, `retrieval`, `llm_ttft`, `tool_execution` — whichever
        the route actually populated, see `agents/graph.py`) — called from
        `adapter.py:LangGraphLLMStream._run()` right after `run_turn()`
        returns. Consumed and cleared by the next `on_conversation_item_added()`
        call that carries a real `tts_node_ttfb` (see module docstring
        "Phase 13"). Overwrites any still-pending value rather than queuing
        multiple turns -- one call's worth of `LangGraphLLMStream._run()`
        completes before the next one starts (sequential turns per
        session), so there is never more than one truly in flight.
        """
        self._pending_graph_latency_ms = dict(latency_ms)
        logger.debug(
            "voice_graph_latency_recorded session_id=%s latency_ms=%s",
            self.session_id,
            latency_ms,
        )

    def total_response_summary(self) -> dict[str, float | int]:
        """Same rollup shape as `summary()` above, over consolidated
        stt+router+retrieval+llm_ttft+tts total-response latencies (see
        `record_graph_latency()`/`on_conversation_item_added()`) instead of
        thinking durations. Empty (all-zero) if no turn has been fully
        consolidated yet, never raises."""
        return _rollup(self._total_response_latencies_ms)

    def on_conversation_item_added(self, item: object) -> None:
        """TTS first-audio latency, from `AgentSession`'s
        `conversation_item_added` events (Phase 12, ADR 0012). Only
        assistant `ChatMessage`s carry a `metrics["tts_node_ttfb"]`
        (`livekit.agents.llm.MetricsReport`, seconds) -- anything else
        (a user message, an `AgentHandoff`, an assistant message with no
        TTS involved, e.g. FAST route with `tts=None`) has nothing to
        extract, and is silently skipped, not an error.

        `session.py:register_event_handlers()` calls this alongside (not
        instead of) its own existing `voice_conversation_item_added` debug
        log line -- this method owns *TTS latency* tracking only.
        """
        metrics = getattr(item, "metrics", None)
        if not metrics:
            return
        ttfb_seconds = metrics.get("tts_node_ttfb")
        if ttfb_seconds is None:
            return

        duration_ms = ttfb_seconds * 1000
        within_budget = duration_ms <= self.tts_budget_ms
        self._tts_latencies_ms.append(duration_ms)
        logger.info(
            "voice_tts_first_audio_ms session_id=%s duration_ms=%.1f "
            "budget_ms=%.1f within_budget=%s",
            self.session_id,
            duration_ms,
            self.tts_budget_ms,
            within_budget,
        )
        if not within_budget:
            logger.warning(
                "voice_tts_latency_exceeded session_id=%s duration_ms=%.1f budget_ms=%.1f",
                self.session_id,
                duration_ms,
                self.tts_budget_ms,
            )

        self._consolidate_turn_latency(tts_first_audio_ms=duration_ms)

    def _consolidate_turn_latency(self, *, tts_first_audio_ms: float) -> None:
        """Merge this turn's graph latency (`record_graph_latency()`, if
        any is pending) with `stt_final_ms` (the most recent completed STT
        latency, same one-turn-at-a-time correlation `on_conversation_item_added()`'s
        docstring above explains) and the just-measured `tts_first_audio_ms`
        into one structured `voice_turn_latency_summary` line — the task's
        "stt_final_ms/router_ms/retrieval_ms/llm_ttft_ms/tts_first_audio_ms/
        total_response_ms, all captured and logged" requirement. No-op if
        nothing is pending (e.g. a FAST/TOOL-route reply with no graph
        latency ever recorded, or `record_graph_latency()` was never
        called — no LangGraph turn happened, e.g. an unprompted system
        message) — `tts_first_audio_ms` is still recorded into
        `_tts_latencies_ms` by the caller either way; only the *combined*
        total needs a graph-side number to mean anything.
        """
        if self._pending_graph_latency_ms is None:
            return

        pending = self._pending_graph_latency_ms
        self._pending_graph_latency_ms = None

        stt_final_ms = self._stt_latencies_ms[-1] if self._stt_latencies_ms else 0.0
        router_ms = pending.get("router", 0.0)
        cache_lookup_ms = pending.get("cache_lookup", 0.0)
        retrieval_ms = pending.get("retrieval", 0.0)
        llm_ttft_ms = pending.get("llm_ttft", 0.0)
        tool_execution_ms = pending.get("tool_execution", 0.0)
        total_response_ms = (
            stt_final_ms
            + router_ms
            + cache_lookup_ms
            + retrieval_ms
            + llm_ttft_ms
            + tool_execution_ms
            + tts_first_audio_ms
        )
        within_budget = total_response_ms <= self.total_response_budget_ms
        self._total_response_latencies_ms.append(total_response_ms)

        logger.info(
            "voice_turn_latency_summary session_id=%s stt_final_ms=%.1f router_ms=%.1f "
            "cache_lookup_ms=%.1f retrieval_ms=%.1f llm_ttft_ms=%.1f "
            "tool_execution_ms=%.1f tts_first_audio_ms=%.1f total_response_ms=%.1f "
            "budget_ms=%.1f within_budget=%s",
            self.session_id,
            stt_final_ms,
            router_ms,
            cache_lookup_ms,
            retrieval_ms,
            llm_ttft_ms,
            tool_execution_ms,
            tts_first_audio_ms,
            total_response_ms,
            self.total_response_budget_ms,
            within_budget,
        )
        if not within_budget:
            logger.warning(
                "voice_turn_latency_exceeded session_id=%s total_response_ms=%.1f budget_ms=%.1f",
                self.session_id,
                total_response_ms,
                self.total_response_budget_ms,
            )

    def _record_turn(self, turn: VoiceTurnMetrics) -> None:
        self._completed_turns.append(turn)
        within_budget = turn.thinking_duration_ms <= self.thinking_budget_ms
        logger.info(
            "voice_turn_thinking_duration session_id=%s duration_ms=%.1f "
            "budget_ms=%.1f within_budget=%s",
            self.session_id,
            turn.thinking_duration_ms,
            self.thinking_budget_ms,
            within_budget,
        )
        if not within_budget:
            logger.warning(
                "voice_turn_thinking_duration_exceeded session_id=%s duration_ms=%.1f "
                "budget_ms=%.1f",
                self.session_id,
                turn.thinking_duration_ms,
                self.thinking_budget_ms,
            )
        self._current_turn = None

    def completed_turns(self) -> list[VoiceTurnMetrics]:
        return list(self._completed_turns)

    def summary(self) -> dict[str, float | int]:
        """A small rollup, the same shape `cache/manager.py:CacheManager.metrics()`
        returns — count/mean/p50/p95/max over completed turns' thinking
        durations. Empty (all-zero) if no turn has completed yet, never
        raises."""
        durations = [t.thinking_duration_ms for t in self._completed_turns if t.is_complete()]
        return _rollup(durations)

    def stt_summary(self) -> dict[str, float | int]:
        """Same rollup shape as `summary()` above, over STT partial->final
        latencies (`on_user_input_transcribed()`) instead of thinking
        durations. Empty (all-zero) if no turn has a measured STT latency
        yet, never raises."""
        return _rollup(self._stt_latencies_ms)

    def tts_summary(self) -> dict[str, float | int]:
        """Same rollup shape as `summary()` above, over TTS first-audio
        latencies (`on_conversation_item_added()`) instead of thinking
        durations. Empty (all-zero) if no assistant turn has produced
        `tts_node_ttfb` yet (no TTS configured, or every turn so far took
        a no-audio route), never raises."""
        return _rollup(self._tts_latencies_ms)


def _rollup(values: list[float]) -> dict[str, float | int]:
    """count/mean/p50/p95/max over `values` — shared by `summary()` and
    `stt_summary()` so both rollups stay identical in shape by
    construction, not by duplicated arithmetic."""
    if not values:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(values)

    def _percentile(pct: float) -> float:
        index = min(len(ordered) - 1, int(round((pct / 100) * (len(ordered) - 1))))
        return ordered[index]

    return {
        "count": len(ordered),
        "mean_ms": sum(ordered) / len(ordered),
        "p50_ms": _percentile(50),
        "p95_ms": _percentile(95),
        "max_ms": max(ordered),
    }
