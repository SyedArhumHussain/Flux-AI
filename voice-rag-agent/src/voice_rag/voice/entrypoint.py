"""The LiveKit agent entry point — connection lifecycle handling (join a
room, wait for the caller, start the session, clean shutdown). This is
what `WorkerOptions(entrypoint_fnc=...)` (`worker.py`) points at; LiveKit's
worker process calls this once per job (one job = one room = one call).

See `docs/adr/0009-livekit-voice-layer.md` for how this fits together
with `adapter.py`/`agent.py`/`session.py`.
"""

from __future__ import annotations

import uuid

from livekit.agents import JobContext
from livekit.agents.voice import room_io

from voice_rag.config import get_settings
from voice_rag.utils.logging import get_logger
from voice_rag.voice.agent import build_agent
from voice_rag.voice.config import VoiceConfig
from voice_rag.voice.providers import get_stt, get_tts, get_vad
from voice_rag.voice.session import VoiceSession, build_agent_session, register_event_handlers

logger = get_logger(__name__)


async def entrypoint(ctx: JobContext) -> None:
    """Connection lifecycle for one call:

    1. Connect to the room (`ctx.connect()`).
    2. Build a session id, `VoiceSession`, `AgentSession` (barge-in/VAD
       config from `VoiceConfig.from_env()`), and register lifecycle
       event handlers (structured logging + latency metrics).
    3. Wait for the caller to join.
    4. Start the session — from this point, `AgentSession` owns the
       audio loop; `adapter.py:LangGraphLLM` is invoked once per
       finalized user turn.
    5. Register a shutdown callback that logs a final per-call summary,
       so a call that ends abnormally (caller hangs up, room closes)
       still gets one, not just the happy-path close event.

    Fails loudly on connection failure (unlike graph nodes, which fail
    soft into a degraded response) — a voice call that can't connect to
    its own transport has nothing to degrade *into*; there's no caller
    to speak a fallback response to yet.
    """
    session_id = ctx.room.name or str(uuid.uuid4())
    logger.info("voice_session_connecting session_id=%s room=%s", session_id, ctx.room.name)

    await ctx.connect()
    logger.info("voice_session_connected session_id=%s", session_id)

    settings = get_settings()
    config = VoiceConfig.from_env()
    namespace = config.default_namespace or settings.cache_default_namespace

    voice_session = VoiceSession(
        session_id=session_id, room_name=ctx.room.name, namespace=namespace
    )
    agent_session = build_agent_session(config)
    tracker = register_event_handlers(agent_session, session_id=session_id)

    async def _log_final_summary(reason: str | None = None) -> None:
        summary = tracker.summary()
        stt_summary = tracker.stt_summary()
        tts_summary = tracker.tts_summary()
        total_summary = tracker.total_response_summary()
        logger.info(
            "voice_session_shutdown session_id=%s reason=%s turns=%d thinking_p50_ms=%.1f "
            "stt_p50_ms=%.1f tts_p50_ms=%.1f total_response_p50_ms=%.1f "
            "total_response_p95_ms=%.1f",
            session_id,
            reason,
            summary["count"],
            summary["p50_ms"],
            stt_summary["p50_ms"],
            tts_summary["p50_ms"],
            total_summary["p50_ms"],
            total_summary["p95_ms"],
        )

    ctx.add_shutdown_callback(_log_final_summary)

    logger.info("voice_session_waiting_for_participant session_id=%s", session_id)
    await ctx.wait_for_participant()
    logger.info("voice_session_participant_joined session_id=%s", session_id)

    # Phase 10 (ADR 0010): real STT (Deepgram Nova-3) + VAD (Silero).
    # Phase 12 (ADR 0012): real TTS (Cartesia Sonic) too — all three are
    # process-wide singletons (`providers.py`).
    agent = build_agent(
        session_id=session_id,
        namespace=namespace,
        stt=get_stt(),
        vad=get_vad(),
        tts=get_tts(),
        metrics_tracker=tracker,
    )
    await agent_session.start(
        agent=agent,
        room=ctx.room,
        room_input_options=room_io.RoomInputOptions(),
        room_output_options=room_io.RoomOutputOptions(),
    )
    logger.info(
        "voice_session_started session_id=%s turns_so_far=%d",
        session_id,
        len(voice_session.turns),
    )
