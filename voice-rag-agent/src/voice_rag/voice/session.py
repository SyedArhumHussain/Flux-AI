"""Per-call session state and `AgentSession` construction/wiring.

`VoiceSession` stays a thin data holder — conversational state belongs
in `AgentState` (`agents/state.py`), not here, per
`docs/development/voice_development.md`. `build_agent_session()` and
`register_event_handlers()` are the real Phase 9 additions: turning
`VoiceConfig` into `AgentSession`'s barge-in/endpointing configuration,
and turning `AgentSession`'s lifecycle events into structured logs +
latency metrics (`metrics.py`) — the task's "voice lifecycle events" and
"structured logging and latency metrics" asks.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from livekit.agents.voice import AgentSession

from voice_rag.utils.logging import get_logger
from voice_rag.voice.config import VoiceConfig
from voice_rag.voice.metrics import VoiceMetricsTracker

logger = get_logger(__name__)


@dataclass
class VoiceSession:
    """Tracks one active voice call end to end. Deliberately minimal —
    see module docstring."""

    session_id: str
    room_name: str
    namespace: str | None = None
    started_at: float = field(default_factory=time.monotonic)
    turns: list[dict[str, Any]] = field(default_factory=list)


def build_agent_session(config: VoiceConfig) -> AgentSession:
    """Construct an `AgentSession` from `VoiceConfig` — barge-in and
    endpointing tunables go through `turn_handling`, the non-deprecated
    `livekit-agents` 1.x API (the flat `allow_interruptions=`/
    `min_interruption_duration=` kwargs `AgentSession.__init__` still
    accepts are deprecated as of the SDK version this project pins —
    confirmed by actually constructing a session with each and checking
    for the deprecation warning, not assumed from documentation alone).

    `stt`/`tts`/`vad` are not set here — they're `Agent`-level, not
    `AgentSession`-level, in this SDK version (`agent.py:build_agent()`
    is where those are wired, per call).
    """
    return AgentSession(
        turn_handling={
            "turn_detection": config.turn_detection,
            "interruption": {
                "enabled": config.interruptions_enabled,
                "mode": config.interruption_mode,
                "min_duration": config.interruption_min_duration_seconds,
                "min_words": config.interruption_min_words,
                "discard_audio_if_uninterruptible": config.discard_audio_if_uninterruptible,
            },
            "endpointing": {
                "min_delay": config.endpointing_min_delay_seconds,
                "max_delay": config.endpointing_max_delay_seconds,
            },
            "preemptive_generation": {"enabled": config.preemptive_generation_enabled},
        },
    )


def register_event_handlers(
    session: AgentSession, *, session_id: str, tracker: VoiceMetricsTracker | None = None
) -> VoiceMetricsTracker:
    """Wire `AgentSession`'s lifecycle events to structured logging +
    `metrics.py:VoiceMetricsTracker`. Returns the tracker (constructed
    fresh if not passed one) so callers can inspect `.summary()`/
    `.completed_turns()` later — e.g. `entrypoint.py` logging a final
    per-call summary on shutdown.

    Every event handler is intentionally tiny and delegates to
    `tracker`/`logger` immediately — this function's only job is
    registration, so it's easy to verify each event is wired to the
    right handler without also having to reason about handler logic
    (`tests/unit/voice/test_session.py` checks registration; `metrics.py`'s
    own tests check the handler logic).
    """
    resolved_tracker = tracker or VoiceMetricsTracker(session_id=session_id)

    @session.on("agent_state_changed")
    def _on_agent_state_changed(event: Any) -> None:
        resolved_tracker.on_agent_state_changed(event.old_state, event.new_state)

    @session.on("user_state_changed")
    def _on_user_state_changed(event: Any) -> None:
        resolved_tracker.on_user_state_changed(event.old_state, event.new_state)

    @session.on("user_input_transcribed")
    def _on_user_input_transcribed(event: Any) -> None:
        # STT latency tracking (Phase 10, ADR 0010) -- alongside, not
        # instead of, the transcript-content logging below (unchanged from
        # ADR 0009).
        resolved_tracker.on_user_input_transcribed(is_final=event.is_final)
        if event.is_final:
            logger.info(
                "voice_user_transcript_final session_id=%s chars=%d",
                session_id,
                len(event.transcript),
            )
        else:
            logger.debug(
                "voice_user_transcript_interim session_id=%s chars=%d",
                session_id,
                len(event.transcript),
            )

    @session.on("conversation_item_added")
    def _on_conversation_item_added(event: Any) -> None:
        # TTS first-audio latency tracking (Phase 12, ADR 0012) -- alongside,
        # not instead of, the content logging below (unchanged from ADR 0009).
        resolved_tracker.on_conversation_item_added(event.item)
        role = getattr(event.item, "role", "unknown")
        logger.debug("voice_conversation_item_added session_id=%s role=%s", session_id, role)

    @session.on("close")
    def _on_close(event: Any) -> None:
        summary = resolved_tracker.summary()
        stt_summary = resolved_tracker.stt_summary()
        tts_summary = resolved_tracker.tts_summary()
        total_summary = resolved_tracker.total_response_summary()
        logger.info(
            "voice_session_closed session_id=%s reason=%s error=%s turns=%d "
            "thinking_p50_ms=%.1f thinking_p95_ms=%.1f stt_p50_ms=%.1f stt_p95_ms=%.1f "
            "tts_p50_ms=%.1f tts_p95_ms=%.1f total_response_p50_ms=%.1f "
            "total_response_p95_ms=%.1f",
            session_id,
            getattr(event, "reason", None),
            getattr(event, "error", None),
            summary["count"],
            summary["p50_ms"],
            summary["p95_ms"],
            stt_summary["p50_ms"],
            stt_summary["p95_ms"],
            tts_summary["p50_ms"],
            tts_summary["p95_ms"],
            total_summary["p50_ms"],
            total_summary["p95_ms"],
        )

    return resolved_tracker
