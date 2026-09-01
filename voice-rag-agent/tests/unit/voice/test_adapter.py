"""Unit tests for `voice/adapter.py` — the LiveKit/LangGraph decoupling
seam. `LangGraphLLM`/`LangGraphLLMStream` are exercised against the REAL
compiled graph (`agents/graph.py:compile_graph()`), not a mock of it —
consistent with `tests/unit/test_graph.py`'s own style (only the LLM
provider boundary inside the graph is faked, never the graph itself).
LiveKit's `ChatContext`/`ChatChunk` are real SDK types too (pure data
structures, no network) — only `run_turn()` is monkeypatched, and only
in the tests that specifically need to control its timing (the
cancellation tests), per `AGENTS.md`: "mock provider boundaries," not
the code under test.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from livekit.agents import llm as lk_llm

import voice_rag.agents.graph as graph_module
import voice_rag.voice.adapter as adapter_module
from voice_rag.cache.manager import get_cache_manager
from voice_rag.config import get_settings
from voice_rag.rag.retriever import get_retriever
from voice_rag.voice.adapter import (
    LangGraphLLM,
    _chunk_response_text,
    _last_user_text,
    run_turn,
)

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "rag"


def _chat_ctx(user_text: str) -> lk_llm.ChatContext:
    ctx = lk_llm.ChatContext.empty()
    ctx.add_message(role="user", content=user_text)
    return ctx


async def _collect(stream: lk_llm.LLMStream) -> str:
    pieces = []
    try:
        async for chunk in stream:
            if chunk.delta and chunk.delta.content:
                pieces.append(chunk.delta.content)
    finally:
        await stream.aclose()
    return "".join(pieces)


# -- _chunk_response_text --


def test_chunk_response_text_preserves_words_and_spacing():
    assert _chunk_response_text("hello world foo") == ["hello ", "world ", "foo"]


def test_chunk_response_text_single_word():
    assert _chunk_response_text("hello") == ["hello"]


def test_chunk_response_text_empty_string():
    assert _chunk_response_text("") == []


# -- _last_user_text --


def test_last_user_text_extracts_the_user_message():
    ctx = lk_llm.ChatContext.empty()
    ctx.add_message(role="system", content="you are helpful")
    ctx.add_message(role="user", content="what is your return policy")
    assert _last_user_text(ctx) == "what is your return policy"


def test_last_user_text_returns_the_most_recent_one():
    ctx = lk_llm.ChatContext.empty()
    ctx.add_message(role="user", content="first question")
    ctx.add_message(role="assistant", content="first answer")
    ctx.add_message(role="user", content="second question")
    assert _last_user_text(ctx) == "second question"


def test_last_user_text_returns_empty_when_no_user_message():
    ctx = lk_llm.ChatContext.empty()
    ctx.add_message(role="system", content="you are helpful")
    assert _last_user_text(ctx) == ""


# -- run_turn: the plain-Python half, no LiveKit types --


@pytest.mark.asyncio
async def test_run_turn_invokes_the_real_graph_fast_route():
    result = await run_turn("hello there", session_id="s1")
    assert result["route"] == "fast"
    assert result["response_text"]
    assert result["response_is_grounded"] is False


@pytest.mark.asyncio
async def test_run_turn_threads_namespace_through_to_the_graph():
    """Namespace isolation (ADR 0007) must survive the voice-layer hop --
    a voice call in one tenant's namespace must not see another
    namespace's cache entries."""
    manager = get_cache_manager()
    manager.store_response(
        "What is your return policy?",
        response_text="Tenant A's answer.",
        response_is_grounded=True,
        retrieved_chunks=[],
        namespace="tenant-a",
    )

    result_a = await run_turn("What is your return policy?", session_id="s1", namespace="tenant-a")
    result_b = await run_turn("What is your return policy?", session_id="s2", namespace="tenant-b")

    assert result_a["cache_hit"] is True
    assert result_a["response_text"] == "Tenant A's answer."
    assert result_b["cache_hit"] is False


# -- LangGraphLLM.chat(): the LiveKit-facing half --


@pytest.mark.asyncio
async def test_chat_streams_the_fast_route_response():
    llm = LangGraphLLM(session_id="s1")
    stream = llm.chat(chat_ctx=_chat_ctx("hello there"))
    text = await _collect(stream)
    assert text == "Hi there! How can I help you today?"


@pytest.mark.asyncio
async def test_chat_streams_more_than_one_chunk():
    """Proves real word-level chunking happens (AgentSession/TTS sees
    incremental chunks), not one giant ChatChunk pretending to stream."""
    llm = LangGraphLLM(session_id="s1")
    stream = llm.chat(chat_ctx=_chat_ctx("hello there"))
    chunk_count = 0
    try:
        async for chunk in stream:
            if chunk.delta and chunk.delta.content:
                chunk_count += 1
    finally:
        await stream.aclose()
    assert chunk_count > 1


@pytest.mark.asyncio
async def test_chat_with_no_user_message_yields_nothing():
    llm = LangGraphLLM(session_id="s1")
    ctx = lk_llm.ChatContext.empty()
    ctx.add_message(role="system", content="system only, no user turn")
    stream = llm.chat(chat_ctx=ctx)
    text = await _collect(stream)
    assert text == ""


@pytest.mark.asyncio
async def test_chat_streams_a_real_rag_route_response(monkeypatch, fake_streaming_provider):
    """The adapter composes correctly with a real (RAG-route) graph
    invocation, not just the trivial FAST route."""
    monkeypatch.setenv("RAG_DOCS_DIR", str(FIXTURES_DIR))
    get_settings.cache_clear()
    get_retriever.cache_clear()
    fake = fake_streaming_provider(tokens=["Brew coffee ", "around 200F."])
    monkeypatch.setattr(graph_module, "get_llm_provider", lambda: fake)
    try:
        llm = LangGraphLLM(session_id="s1")
        stream = llm.chat(chat_ctx=_chat_ctx("What water temperature should I use to brew coffee?"))
        text = await _collect(stream)
        assert text == "Brew coffee around 200F."
    finally:
        get_settings.cache_clear()
        get_retriever.cache_clear()


@pytest.mark.asyncio
async def test_chat_streams_a_real_tool_route_response():
    llm = LangGraphLLM(session_id="s1")
    stream = llm.chat(chat_ctx=_chat_ctx("what's the status of order ORD-5001"))
    text = await _collect(stream)
    assert "shipped" in text


# -- metrics_tracker: Phase 13 latency-consolidation handoff --


@pytest.mark.asyncio
async def test_chat_hands_graph_latency_to_the_metrics_tracker_when_given_one():
    """`LangGraphLLMStream._run()` must call
    `metrics_tracker.record_graph_latency()` with the graph's own
    `latency_ms` dict once `run_turn()` returns -- the seam
    `metrics.py:_consolidate_turn_latency()` needs to produce a real
    `total_response_ms` (Phase 13)."""
    from voice_rag.voice.metrics import VoiceMetricsTracker

    tracker = VoiceMetricsTracker(session_id="s1")
    llm = LangGraphLLM(session_id="s1", metrics_tracker=tracker)
    stream = llm.chat(chat_ctx=_chat_ctx("hello there"))
    await _collect(stream)

    assert tracker._pending_graph_latency_ms is not None
    assert "router" in tracker._pending_graph_latency_ms


@pytest.mark.asyncio
async def test_chat_with_no_metrics_tracker_does_not_crash():
    """`metrics_tracker` is optional (unit tests routinely construct
    `LangGraphLLM` without one, as every test above this does) -- `_run()`
    must not assume it's present."""
    llm = LangGraphLLM(session_id="s1")
    stream = llm.chat(chat_ctx=_chat_ctx("hello there"))
    text = await _collect(stream)
    assert text == "Hi there! How can I help you today?"


# -- Barge-in: cancellation must propagate, never be swallowed --


@pytest.mark.asyncio
async def test_cancellation_propagates_out_of_the_stream(monkeypatch):
    """Isolates the adapter's own behavior: if the in-flight turn is
    cancelled mid-flight, the cancellation must reach the caller
    (AgentSession), not be swallowed anywhere in `_run()`."""

    async def _slow_run_turn(user_transcript, *, session_id, namespace=None):
        await asyncio.sleep(10.0)
        return {"response_text": "should never be reached"}

    monkeypatch.setattr(adapter_module, "run_turn", _slow_run_turn)

    llm = LangGraphLLM(session_id="s1")
    stream = llm.chat(chat_ctx=_chat_ctx("hello there"))
    task = asyncio.ensure_future(stream.__anext__())
    await asyncio.sleep(0.02)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    await stream.aclose()


@pytest.mark.asyncio
async def test_cancellation_propagates_through_the_real_graph(monkeypatch):
    """The stronger version of the test above: cancels mid-flight
    through the REAL compiled graph (real retrieve_node -> generate_node,
    a real slow provider), proving `agents/graph.py`'s own
    `except Exception:` fail-soft blocks don't accidentally swallow
    `asyncio.CancelledError` (it's `BaseException`, not `Exception`, so
    they structurally can't -- this test confirms that holds in
    practice, not just in theory)."""

    class _HangingProvider:
        async def stream(self, system, user):
            await asyncio.sleep(10.0)
            yield "never reached"

    monkeypatch.setenv("RAG_DOCS_DIR", str(FIXTURES_DIR))
    get_settings.cache_clear()
    get_retriever.cache_clear()
    monkeypatch.setattr(graph_module, "get_llm_provider", lambda: _HangingProvider())
    try:
        llm = LangGraphLLM(session_id="s1")
        stream = llm.chat(chat_ctx=_chat_ctx("What water temperature should I use to brew coffee?"))
        task = asyncio.ensure_future(stream.__anext__())
        await asyncio.sleep(0.05)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        await stream.aclose()
    finally:
        get_settings.cache_clear()
        get_retriever.cache_clear()


@pytest.mark.asyncio
async def test_unexpected_run_turn_failure_is_not_silently_swallowed(monkeypatch):
    """A genuine bug in `run_turn()` (not a provider failure -- those are
    already handled inside `agents/graph.py`'s own fail-soft nodes) must
    surface, not vanish."""

    async def _broken_run_turn(user_transcript, *, session_id, namespace=None):
        raise RuntimeError("simulated bug")

    monkeypatch.setattr(adapter_module, "run_turn", _broken_run_turn)

    llm = LangGraphLLM(session_id="s1")
    stream = llm.chat(chat_ctx=_chat_ctx("hello there"))
    with pytest.raises(Exception):  # noqa: B017 - the SDK wraps/re-raises; type is its concern
        async for _ in stream:
            pass
    await stream.aclose()
