"""The clean seam between LiveKit's `AgentSession` and this project's
LangGraph orchestration (`agents/graph.py`) — see
`docs/adr/0009-livekit-voice-layer.md` for the full design.

**Decoupling contract**: `agents/graph.py` (and everything it calls —
`rag/`, `cache/`, `tools/`, `llm/`) has zero knowledge of LiveKit and is
never imported from here in a way that couples it back. This module is
the *only* place in the codebase that imports both `livekit.agents` and
`voice_rag.agents.graph` — the dependency arrow points one way
(`voice/` -> `agents/`), never the other. Deleting this whole module (or
swapping LiveKit for a different transport entirely) would not require
touching `agents/graph.py` at all; that's the property this design is
optimizing for, not just an incidental result of file placement.

`run_turn()` is the plain-Python half of that seam (no LiveKit types in
its signature) — the part worth unit-testing on its own, independent of
whether LiveKit's plugin machinery is exercised. `LangGraphLLM`/
`LangGraphLLMStream` are the LiveKit-facing half: a `livekit.agents.llm.LLM`
implementation whose `.chat()` doesn't call a hosted model — it calls
`run_turn()` and streams the result back as `ChatChunk`s, so from
`AgentSession`'s point of view this is just another LLM plugin.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from livekit.agents import llm as lk_llm
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)

from voice_rag.agents.graph import compile_graph
from voice_rag.utils.logging import get_logger
from voice_rag.voice.metrics import VoiceMetricsTracker

logger = get_logger(__name__)


# `generate_node`/`llm/streaming.py` fully buffer the LLM response into
# `AgentState["response_text"]` before returning (ADR 0005's documented,
# still-open limitation — PROJECT_STATUS.md "Incremental TTS hand-off").
# `run_turn()` inherits that: it cannot yield real incremental tokens
# because none exist yet by the time it returns. `LangGraphLLMStream`
# chunks the buffered text on whitespace before streaming it out to
# AgentSession/TTS, so this adapter's *interface* is real token-by-token
# streaming (AgentSession sees a normal async LLM stream, and TTS can
# start on the first chunk) even though the *underlying* generation is
# not yet incremental. Closing that gap for real means reworking
# `generate_node` to hand `stream_response()` off directly (tracked
# already — PROJECT_STATUS.md "Next step" #10), not something this
# adapter can fix on its own without touching `agents/graph.py`.
def _chunk_response_text(text: str) -> list[str]:
    if not text:
        return []
    words = text.split(" ")
    # Keep the trailing space on every word but the last so TTS receives
    # naturally-spaced text back, not "word1word2word3".
    return [f"{w} " for w in words[:-1]] + [words[-1]]


async def run_turn(
    user_transcript: str,
    *,
    session_id: str,
    namespace: str | None = None,
) -> dict[str, Any]:
    """Invoke one turn of the compiled LangGraph graph — the plain-Python
    half of the LiveKit/LangGraph seam, with no LiveKit types anywhere in
    its signature. This is what `session_id`/`namespace`/`user_transcript`
    look like on *this* side of the adapter; `LangGraphLLMStream._run()`
    is responsible for translating LiveKit's `ChatContext` into these
    plain arguments before calling here.

    Returns the graph's final `AgentState` dict as-is (`response_text`,
    `response_is_grounded`, `route`, `latency_ms`, ...) — callers that
    only need the reply text still get the rest for free (logging,
    metrics), without this function guessing what they'll want.

    `compile_graph()` is called fresh, not cached at module scope: it's
    cheap (pure graph-structure assembly, no I/O — the same reason
    `agents/graph.py`'s own tests call it directly per-test) and this way
    `run_turn()` always reflects the current process's `get_settings()`/
    `get_retriever()`/`get_cache_manager()`/`get_tool_registry()`
    singletons rather than capturing stale ones at import time.
    """
    graph = compile_graph()
    result = await graph.ainvoke(
        {
            "session_id": session_id,
            "user_transcript": user_transcript,
            "namespace": namespace or "",
        }
    )
    logger.debug(
        "run_turn: session_id=%s route=%s grounded=%s response_chars=%d",
        session_id,
        result.get("route"),
        result.get("response_is_grounded"),
        len(result.get("response_text", "")),
    )
    return result


class LangGraphLLMStream(lk_llm.LLMStream):
    """One turn's worth of streamed output, backed by `run_turn()`
    instead of a hosted model's streaming API.

    Cancellation (barge-in) is not handled with a try/except here on
    purpose: `asyncio.CancelledError` is `BaseException`, not `Exception`,
    in every Python version this project targets (>=3.11), so it already
    propagates straight through `run_turn()` -> `graph.ainvoke()` and out
    of `_run()` without being caught by any of `agents/graph.py`'s own
    `except Exception:` fail-soft blocks (`retrieve_node`/`generate_node`/
    `tool_node`/`cache_lookup_node`/`cache_store_node`/`router_node` all
    use that exact pattern). When `AgentSession` cancels this stream's
    task on an interruption, the in-flight graph turn is genuinely
    cancelled, not silently left running — see
    `tests/unit/voice/test_adapter.py` for a test that proves this rather
    than assumes it.
    """

    def __init__(
        self,
        llm: LangGraphLLM,
        *,
        chat_ctx: lk_llm.ChatContext,
        tools: list[lk_llm.Tool],
        conn_options: APIConnectOptions,
        session_id: str,
        namespace: str | None,
        metrics_tracker: VoiceMetricsTracker | None = None,
    ) -> None:
        super().__init__(llm, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._session_id = session_id
        self._namespace = namespace
        self._metrics_tracker = metrics_tracker

    async def _run(self) -> None:
        user_transcript = _last_user_text(self._chat_ctx)
        if not user_transcript:
            logger.warning(
                "LangGraphLLMStream: no user message found in chat_ctx, session_id=%s",
                self._session_id,
            )
            return

        start = time.monotonic()
        result = await run_turn(
            user_transcript, session_id=self._session_id, namespace=self._namespace
        )
        duration_ms = (time.monotonic() - start) * 1000
        logger.info(
            "voice_turn_completed session_id=%s route=%s grounded=%s duration_ms=%.1f "
            "latency_ms=%s",
            self._session_id,
            result.get("route"),
            result.get("response_is_grounded"),
            duration_ms,
            result.get("latency_ms"),
        )
        # Hand the graph's own per-stage numbers (router/cache_lookup/
        # retrieval/llm_ttft/tool_execution) to the transport-layer
        # tracker, which consolidates them with STT (already measured) and
        # TTS (measured next, once AgentSession's `conversation_item_added`
        # fires for this turn's reply) into one `total_response_ms` -- see
        # `metrics.py`'s module docstring "Phase 13".
        if self._metrics_tracker is not None:
            self._metrics_tracker.record_graph_latency(result.get("latency_ms", {}))

        response_text = result.get("response_text", "")
        for piece in _chunk_response_text(response_text):
            self._event_ch.send_nowait(
                lk_llm.ChatChunk(
                    id=str(uuid.uuid4()),
                    delta=lk_llm.ChoiceDelta(role="assistant", content=piece),
                )
            )


class LangGraphLLM(lk_llm.LLM):
    """`AgentSession(llm=LangGraphLLM(...))` — this is the entire
    integration point. AgentSession treats this exactly like any other
    LLM plugin (Anthropic, OpenAI, ...); it has no idea `.chat()` is
    backed by a LangGraph invocation instead of a hosted model's API.

    One instance per active call (constructed in `agent.py:build_agent()`,
    which is called once per session in `entrypoint.py`) so `session_id`/
    `namespace` are bound at construction time, not threaded through
    LiveKit's chat-context plumbing (which has no concept of either).

    `tools`/`parallel_tool_calls`/`tool_choice` (LiveKit's own function-
    calling surface) are accepted for interface compatibility but not
    used: tool execution already happens *inside* the graph
    (`agents/graph.py:tool_node`, `docs/adr/0008-tool-architecture.md`),
    selected by the Fast Router before this adapter is ever reached on
    the TOOL route. Wiring LiveKit-level tool-calling on top would be a
    second, redundant tool-selection mechanism, not an addition.
    """

    def __init__(
        self,
        *,
        session_id: str,
        namespace: str | None = None,
        metrics_tracker: VoiceMetricsTracker | None = None,
    ) -> None:
        super().__init__()
        self._session_id = session_id
        self._namespace = namespace
        self._metrics_tracker = metrics_tracker

    @property
    def model(self) -> str:
        return "langgraph-voice-rag"

    def chat(
        self,
        *,
        chat_ctx: lk_llm.ChatContext,
        tools: list[lk_llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[lk_llm.ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> LangGraphLLMStream:
        return LangGraphLLMStream(
            self,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
            session_id=self._session_id,
            namespace=self._namespace,
            metrics_tracker=self._metrics_tracker,
        )


def _last_user_text(chat_ctx: lk_llm.ChatContext) -> str:
    """The most recent user turn's text — what `agents/router.py:route_query()`
    treats as `user_transcript`. AgentSession only calls `LLM.chat()` once
    a turn is finalized (per `VoiceConfig.turn_detection`), so there is no
    separate interim/final filtering to do here — that distinction is
    already resolved before this adapter is ever invoked."""
    for message in reversed(chat_ctx.items):
        if getattr(message, "role", None) == "user":
            return (message.text_content or "").strip()
    return ""
