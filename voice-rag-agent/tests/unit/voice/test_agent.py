import asyncio
import logging
from unittest.mock import MagicMock

import pytest
from livekit.agents import llm as lk_llm
from livekit.agents.voice import Agent

import voice_rag.voice.adapter as adapter_module
from voice_rag.voice.adapter import LangGraphLLM
from voice_rag.voice.agent import build_agent


def test_build_agent_returns_an_agent_wired_to_the_langgraph_adapter():
    agent = build_agent(session_id="s1")
    assert isinstance(agent, Agent)
    assert isinstance(agent.llm, LangGraphLLM)
    assert agent.llm._session_id == "s1"


def test_build_agent_threads_namespace_into_the_adapter():
    agent = build_agent(session_id="s1", namespace="tenant-a")
    assert agent.llm._namespace == "tenant-a"


def test_build_agent_warns_when_stt_is_unconfigured(caplog):
    with caplog.at_level(logging.WARNING, logger="voice_rag.voice.agent"):
        build_agent(session_id="s1")
    assert any("no STT provider configured" in r.message for r in caplog.records)


def test_build_agent_warns_when_tts_is_unconfigured(caplog):
    with caplog.at_level(logging.WARNING, logger="voice_rag.voice.agent"):
        build_agent(session_id="s1")
    assert any("no TTS provider configured" in r.message for r in caplog.records)


def test_build_agent_accepts_injected_stt_tts_vad_without_warning(caplog):
    fake_stt = MagicMock()
    fake_tts = MagicMock()
    fake_vad = MagicMock()

    with caplog.at_level(logging.WARNING, logger="voice_rag.voice.agent"):
        agent = build_agent(session_id="s1", stt=fake_stt, tts=fake_tts, vad=fake_vad)

    assert not any("not configured" in r.message for r in caplog.records)
    assert agent.stt is fake_stt
    assert agent.tts is fake_tts
    assert agent.vad is fake_vad


@pytest.mark.asyncio
async def test_a_final_transcript_still_reaches_the_langgraph_adapter_with_stt_vad_tts_configured():
    """The "LangGraph handoff" requirement (Phase 10/12, ADR 0010/0012):
    wiring real (here, mocked) STT/VAD/TTS into the Agent must not
    disturb the existing STT-finalized-transcript -> `LangGraphLLM` ->
    compiled-graph path `test_adapter.py` already proves in isolation.
    `AgentSession` hands `LLM.chat()` a `ChatContext` once a turn is
    finalized; this drives that exact seam directly against the `Agent`
    built here, with STT/VAD/TTS all present (not `None`, unlike every
    other `build_agent()` test in this file) -- the streamed LLM output
    this proves is exactly what `AgentSession` would pipe into the
    (mocked) TTS stream next, entirely inside SDK-internal machinery this
    codebase doesn't own or need to re-implement (ADR 0012)."""
    agent = build_agent(session_id="s1", stt=MagicMock(), vad=MagicMock(), tts=MagicMock())

    chat_ctx = lk_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="hello there")
    stream = agent.llm.chat(chat_ctx=chat_ctx)
    pieces = []
    try:
        async for chunk in stream:
            if chunk.delta and chunk.delta.content:
                pieces.append(chunk.delta.content)
    finally:
        await stream.aclose()

    assert "".join(pieces) == "Hi there! How can I help you today?"


@pytest.mark.asyncio
async def test_barge_in_cancellation_still_propagates_with_tts_configured(monkeypatch):
    """Requirement: "confirm that the interruption/cancellation logic
    applies to the audio stream" (ADR 0012). `AgentSession` halts Cartesia
    audio on a barge-in by cancelling the same generation task this
    Agent's `LLMStream` runs under (`SpeechHandle.interrupt()` ->
    `_cancel()`, confirmed by inspecting the installed `livekit-agents`
    SDK -- see ADR 0012 "Decision"); that cancellation is entirely
    SDK-internal machinery downstream of `agent.llm`, not something this
    codebase implements. What *is* this codebase's job, and what this
    test proves: adding a (mocked) TTS to the same `Agent` does not
    disturb the upstream half of that contract -- `LangGraphLLMStream`
    still propagates `asyncio.CancelledError` cleanly out of an
    in-flight turn, the same property `test_adapter.py`'s cancellation
    tests already prove for a bare `LangGraphLLM` with no `Agent`/TTS
    involved at all.
    """

    async def _slow_run_turn(user_transcript, *, session_id, namespace=None):
        await asyncio.sleep(10.0)
        return {"response_text": "should never be reached"}

    monkeypatch.setattr(adapter_module, "run_turn", _slow_run_turn)

    agent = build_agent(session_id="s1", stt=MagicMock(), vad=MagicMock(), tts=MagicMock())
    chat_ctx = lk_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="hello there")
    stream = agent.llm.chat(chat_ctx=chat_ctx)

    task = asyncio.ensure_future(stream.__anext__())
    await asyncio.sleep(0.02)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    await stream.aclose()
