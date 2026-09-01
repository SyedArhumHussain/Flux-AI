"""Unit tests for `voice/session.py`. `build_agent_session()` constructs
a real `AgentSession` (pure object construction, no network — same
"real SDK types, no network" pattern `test_adapter.py` uses). Tests that
touch `AgentSession` are `async def` (pytest-asyncio, `asyncio_mode =
"auto"`): constructing it outside a running event loop triggers an SDK-
internal `asyncio.get_event_loop()` deprecation warning that doesn't
reflect real usage — production always constructs it inside the async
`entrypoint()` (`entrypoint.py`).

`register_event_handlers()` is tested by emitting real LiveKit event
objects through the real session's emitter (`AgentSession.emit(...)`,
its own public test/debug surface) and checking the tracker/log output —
not by inspecting registration internals.
"""

from __future__ import annotations

import logging

import pytest
from livekit.agents import llm as lk_llm
from livekit.agents.voice import AgentSession
from livekit.agents.voice.events import (
    AgentStateChangedEvent,
    CloseEvent,
    ConversationItemAddedEvent,
    UserInputTranscribedEvent,
    UserStateChangedEvent,
)

from voice_rag.voice.config import VoiceConfig
from voice_rag.voice.metrics import VoiceMetricsTracker
from voice_rag.voice.session import VoiceSession, build_agent_session, register_event_handlers


def test_voice_session_is_a_thin_data_holder():
    session = VoiceSession(session_id="s1", room_name="room-1", namespace="tenant-a")
    assert session.session_id == "s1"
    assert session.room_name == "room-1"
    assert session.namespace == "tenant-a"
    assert session.turns == []
    assert session.started_at > 0


@pytest.mark.asyncio
async def test_build_agent_session_returns_a_real_agent_session():
    session = build_agent_session(VoiceConfig())
    assert isinstance(session, AgentSession)


@pytest.mark.asyncio
async def test_build_agent_session_applies_interruption_config():
    config = VoiceConfig(interruptions_enabled=False, interruption_min_duration_seconds=1.2)
    session = build_agent_session(config)
    # AgentSession resolves turn_handling into its own internal options
    # object on construction -- assert on the resolved value, not on
    # what we passed in, so this test would fail if the SDK's own
    # defaulting/merging behavior ever changed underneath us.
    interruption = session._opts.turn_handling["interruption"]
    assert interruption["enabled"] is False
    assert interruption["min_duration"] == 1.2


@pytest.mark.asyncio
async def test_register_event_handlers_returns_a_tracker():
    session = build_agent_session(VoiceConfig())
    tracker = register_event_handlers(session, session_id="s1")
    assert isinstance(tracker, VoiceMetricsTracker)
    assert tracker.session_id == "s1"


@pytest.mark.asyncio
async def test_register_event_handlers_uses_the_passed_tracker_if_given():
    session = build_agent_session(VoiceConfig())
    tracker = VoiceMetricsTracker(session_id="s1")
    returned = register_event_handlers(session, session_id="s1", tracker=tracker)
    assert returned is tracker


@pytest.mark.asyncio
async def test_agent_state_changed_event_reaches_the_tracker():
    session = build_agent_session(VoiceConfig())
    tracker = register_event_handlers(session, session_id="s1")

    session.emit(
        "agent_state_changed", AgentStateChangedEvent(old_state="idle", new_state="thinking")
    )
    session.emit(
        "agent_state_changed", AgentStateChangedEvent(old_state="thinking", new_state="speaking")
    )

    assert len(tracker.completed_turns()) == 1


@pytest.mark.asyncio
async def test_user_state_changed_event_reaches_the_tracker(caplog):
    """The log line itself is emitted by `metrics.py:VoiceMetricsTracker`
    (session.py's own handler just delegates to it) -- this test proves
    the *wiring* (session.emit -> tracker method), not metrics.py's own
    logging, which `test_metrics.py` already covers directly."""
    session = build_agent_session(VoiceConfig())
    register_event_handlers(session, session_id="s1")

    with caplog.at_level(logging.INFO, logger="voice_rag.voice.metrics"):
        session.emit(
            "user_state_changed", UserStateChangedEvent(old_state="away", new_state="listening")
        )
    assert any("voice_user_state_changed" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_user_input_transcribed_final_is_logged_at_info(caplog):
    session = build_agent_session(VoiceConfig())
    register_event_handlers(session, session_id="s1")

    with caplog.at_level(logging.INFO, logger="voice_rag.voice.session"):
        session.emit(
            "user_input_transcribed",
            UserInputTranscribedEvent(transcript="what is your return policy", is_final=True),
        )
    assert any("voice_user_transcript_final" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_user_input_transcribed_events_reach_the_stt_tracker(caplog):
    """Phase 10 (ADR 0010): `session.py`'s handler must delegate to
    `tracker.on_user_input_transcribed()` (STT latency) in addition to
    its existing content logging -- this proves the *wiring*
    (session.emit -> tracker method), not metrics.py's own logging logic,
    which `test_metrics.py` already covers directly (same split
    `test_user_state_changed_event_reaches_the_tracker` above uses)."""
    session = build_agent_session(VoiceConfig())
    tracker = register_event_handlers(session, session_id="s1")

    with caplog.at_level(logging.INFO, logger="voice_rag.voice.metrics"):
        session.emit(
            "user_input_transcribed",
            UserInputTranscribedEvent(transcript="what is", is_final=False),
        )
        session.emit(
            "user_input_transcribed",
            UserInputTranscribedEvent(transcript="what is your return policy", is_final=True),
        )

    assert tracker.stt_summary()["count"] == 1
    assert any("voice_stt_partial_to_final_ms" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_conversation_item_added_events_reach_the_tts_tracker(caplog):
    """Phase 12 (ADR 0012): `session.py`'s handler must delegate to
    `tracker.on_conversation_item_added()` (TTS first-audio latency) in
    addition to its existing content logging -- same wiring-only split as
    `test_user_input_transcribed_events_reach_the_stt_tracker` above."""
    session = build_agent_session(VoiceConfig())
    tracker = register_event_handlers(session, session_id="s1")

    assistant_msg = lk_llm.ChatMessage(
        role="assistant",
        content=["Hi there!"],
        metrics={"tts_node_ttfb": 0.045},
    )
    with caplog.at_level(logging.INFO, logger="voice_rag.voice.metrics"):
        session.emit("conversation_item_added", ConversationItemAddedEvent(item=assistant_msg))

    assert tracker.tts_summary()["count"] == 1
    assert any("voice_tts_first_audio_ms" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_close_event_logs_a_summary(caplog):
    session = build_agent_session(VoiceConfig())
    register_event_handlers(session, session_id="s1")

    with caplog.at_level(logging.INFO, logger="voice_rag.voice.session"):
        session.emit("close", CloseEvent(reason="job_shutdown"))
    assert any("voice_session_closed" in r.message for r in caplog.records)
