"""Builds the LiveKit `Agent` (the "persona" LiveKit's `AgentSession`
runs) wired to `adapter.py:LangGraphLLM`. See
`docs/adr/0009-livekit-voice-layer.md`,
`docs/adr/0010-deepgram-stt-silero-vad.md`, and
`docs/adr/0012-cartesia-streaming-tts.md`.
"""

from __future__ import annotations

from livekit.agents import stt as lk_stt
from livekit.agents import tts as lk_tts
from livekit.agents import vad as lk_vad
from livekit.agents.voice import Agent

from voice_rag.utils.logging import get_logger
from voice_rag.voice.adapter import LangGraphLLM
from voice_rag.voice.metrics import VoiceMetricsTracker

logger = get_logger(__name__)

# Not consumed by `LangGraphLLM.chat()` (which builds its own grounded,
# voice-appropriate system prompt per turn via `llm/prompts.py:build_system_prompt()`,
# inside `generate_node` -- see adapter.py). This exists for operator-
# facing clarity (shows up in LiveKit's own session logs/traces) and for
# any built-in AgentSession behavior that reads it (e.g. default replies
# before the first turn), not as a second source of grounding rules.
_AGENT_INSTRUCTIONS = (
    "You are a voice assistant that answers questions from a knowledge base "
    "and can look up customer and order information. Actual response "
    "generation and grounding rules are enforced by the LangGraph backend "
    "(see src/voice_rag/llm/prompts.py), not by these instructions."
)


def build_agent(
    *,
    session_id: str,
    namespace: str | None = None,
    stt: lk_stt.STT | None = None,
    tts: lk_tts.TTS | None = None,
    vad: lk_vad.VAD | None = None,
    metrics_tracker: VoiceMetricsTracker | None = None,
) -> Agent:
    """Construct the `Agent` for one call.

    `stt`/`tts`/`vad` are injectable extension points, left unconfigured
    (`None`) by default here — `entrypoint.py` passes real instances from
    `voice/providers.py` (`get_stt()`/`get_vad()` since ADR 0010,
    `get_tts()` since ADR 0012). Passing `None` for any of them is still a
    valid, explicitly-logged state (same "unconfigured is a real state,
    not a silent gap" contract `rag/retriever.py:build_retriever` already
    established for an unset `RAG_DOCS_DIR`), not an accidental omission —
    e.g. a call with no `CARTESIA_API_KEY` configured.

    `metrics_tracker` (Phase 13, `docs/adr/0013-voice-rag-integration-verification.md`)
    is the same `VoiceMetricsTracker` instance `entrypoint.py` already
    registered against `AgentSession`'s lifecycle events
    (`session.py:register_event_handlers()`) — threaded through here so
    `LangGraphLLM`/`LangGraphLLMStream` can hand it the graph's own
    `latency_ms` per turn (`adapter.py:LangGraphLLMStream._run()`),
    letting it consolidate STT + router + retrieval + LLM TTFT + TTS into
    one `total_response_ms` per turn instead of two disconnected
    instruments. `None`-able like `stt`/`tts`/`vad` — a turn simply isn't
    latency-consolidated if no tracker is wired (unit tests construct
    `Agent`s without one routinely).
    """
    if stt is None:
        logger.warning(
            "build_agent: no STT provider configured (session_id=%s) — "
            "this agent cannot transcribe caller audio (missing DEEPGRAM_API_KEY? "
            "see ADR 0010)",
            session_id,
        )
    if tts is None:
        logger.warning(
            "build_agent: no TTS provider configured (session_id=%s) — "
            "this agent cannot speak its replies (missing CARTESIA_API_KEY? "
            "see ADR 0012)",
            session_id,
        )
    if vad is None:
        logger.info(
            "build_agent: no VAD provider configured (session_id=%s) — "
            "turn detection falls back to STT-based endpointing "
            "(VoiceConfig.turn_detection)",
            session_id,
        )

    return Agent(
        instructions=_AGENT_INSTRUCTIONS,
        llm=LangGraphLLM(
            session_id=session_id, namespace=namespace, metrics_tracker=metrics_tracker
        ),
        stt=stt,
        tts=tts,
        vad=vad,
    )
