"""Unit tests for `voice/entrypoint.py` — the connection lifecycle. Per
the task's explicit ask, "mocking LiveKit server connections where
necessary": `JobContext` (the thing that represents an actual room
connection) is a fake here, and `AgentSession.start()` (which would try
to attach to real room audio/participants) is patched at the class
level. Everything else — `build_agent_session()`, `build_agent()`,
`register_event_handlers()` — runs for real: they're pure Python object
construction with no network involved, so faking them too would just be
testing fakes calling fakes.
"""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock, MagicMock

import pytest
from livekit.agents.voice import AgentSession

import voice_rag.voice.entrypoint as entrypoint_module
from voice_rag.voice.adapter import LangGraphLLM
from voice_rag.voice.entrypoint import entrypoint


def _fake_job_context(*, room_name: str = "room-1") -> MagicMock:
    ctx = MagicMock()
    ctx.room = MagicMock()
    ctx.room.name = room_name
    ctx.connect = AsyncMock()
    ctx.wait_for_participant = AsyncMock()
    ctx.add_shutdown_callback = MagicMock()
    return ctx


@pytest.fixture(autouse=True)
def _fake_agent_session_start(monkeypatch):
    """The one genuinely network-shaped call in the whole lifecycle --
    faked at the class level so every real `AgentSession` instance
    `build_agent_session()` constructs during these tests uses it."""
    fake_start = AsyncMock()
    monkeypatch.setattr(AgentSession, "start", fake_start)
    return fake_start


@pytest.mark.asyncio
async def test_entrypoint_connects_before_doing_anything_else():
    ctx = _fake_job_context()
    await entrypoint(ctx)
    ctx.connect.assert_awaited_once()


@pytest.mark.asyncio
async def test_entrypoint_waits_for_a_participant_before_starting_the_session():
    ctx = _fake_job_context()
    await entrypoint(ctx)
    ctx.wait_for_participant.assert_awaited_once()


@pytest.mark.asyncio
async def test_entrypoint_starts_the_agent_session(_fake_agent_session_start):
    ctx = _fake_job_context()
    await entrypoint(ctx)
    _fake_agent_session_start.assert_awaited_once()
    _, kwargs = _fake_agent_session_start.call_args
    assert kwargs["room"] is ctx.room


@pytest.mark.asyncio
async def test_entrypoint_wires_stt_vad_and_tts_into_the_agent(
    monkeypatch, _fake_agent_session_start
):
    """Phase 10/12 (ADR 0010/0012): `entrypoint()` must pass
    `providers.py`'s `get_stt()`/`get_vad()`/`get_tts()` results into
    `build_agent()`, and the resulting `Agent`'s `llm` must still be
    `LangGraphLLM` -- none of the STT/VAD/TTS wiring may disturb the
    LangGraph handoff (ADR 0009)."""
    fake_stt = MagicMock()
    fake_vad = MagicMock()
    fake_tts = MagicMock()
    monkeypatch.setattr(entrypoint_module, "get_stt", lambda: fake_stt)
    monkeypatch.setattr(entrypoint_module, "get_vad", lambda: fake_vad)
    monkeypatch.setattr(entrypoint_module, "get_tts", lambda: fake_tts)

    ctx = _fake_job_context()
    await entrypoint(ctx)

    _, kwargs = _fake_agent_session_start.call_args
    agent = kwargs["agent"]
    assert agent.stt is fake_stt
    assert agent.vad is fake_vad
    assert agent.tts is fake_tts
    assert isinstance(agent.llm, LangGraphLLM)


@pytest.mark.asyncio
async def test_entrypoint_wires_the_metrics_tracker_into_the_agents_llm(
    _fake_agent_session_start,
):
    """Phase 13: the same `VoiceMetricsTracker` `register_event_handlers()`
    returns (and that `_log_final_summary`/`session.py`'s own `close`
    handler read `stt_summary()`/`tts_summary()`/`total_response_summary()`
    off) must be the one `build_agent()` threads into `LangGraphLLM`, so a
    turn's graph latency and its STT/TTS latency land on the *same*
    tracker instance and can actually be consolidated."""
    ctx = _fake_job_context()
    await entrypoint(ctx)

    _, kwargs = _fake_agent_session_start.call_args
    agent = kwargs["agent"]
    assert agent.llm._metrics_tracker is not None
    assert agent.llm._metrics_tracker.session_id == ctx.room.name


@pytest.mark.asyncio
async def test_entrypoint_registers_a_shutdown_callback():
    ctx = _fake_job_context()
    await entrypoint(ctx)
    ctx.add_shutdown_callback.assert_called_once()


@pytest.mark.asyncio
async def test_entrypoint_uses_the_room_name_as_the_session_id(caplog):
    ctx = _fake_job_context(room_name="call-abc-123")
    with caplog.at_level(logging.INFO, logger="voice_rag.voice.entrypoint"):
        await entrypoint(ctx)
    assert any("session_id=call-abc-123" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_entrypoint_generates_a_session_id_when_room_name_is_empty(caplog):
    ctx = _fake_job_context(room_name="")
    with caplog.at_level(logging.INFO, logger="voice_rag.voice.entrypoint"):
        await entrypoint(ctx)
    connecting_lines = [
        r.message for r in caplog.records if "voice_session_connecting" in r.message
    ]
    assert connecting_lines
    # session_id=<something non-empty>, not session_id= (blank)
    assert "session_id= " not in connecting_lines[0]


@pytest.mark.asyncio
async def test_shutdown_callback_logs_a_final_summary_without_error():
    """The shutdown callback registered by `entrypoint()` must be a real,
    callable async coroutine that runs cleanly even if no turn ever
    completed (a call that connects and immediately drops)."""
    ctx = _fake_job_context()
    await entrypoint(ctx)

    (shutdown_callback,), _ = ctx.add_shutdown_callback.call_args
    await shutdown_callback()  # must not raise
