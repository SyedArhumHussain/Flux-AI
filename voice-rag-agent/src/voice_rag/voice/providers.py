"""Real STT/VAD/TTS provider construction — Deepgram Nova-3 (STT), Silero
(VAD), and Cartesia Sonic (TTS). See
`docs/adr/0010-deepgram-stt-silero-vad.md`/`docs/adr/0012-cartesia-streaming-tts.md`.

Mirrors `rag/retriever.py`'s `build_retriever`/`get_retriever`
factory-plus-cache pair, applied three times: `build_stt()`/`build_vad()`/
`build_tts()` do the actual construction (and stay pure functions of a
passed-in config, so they're easy to unit-test without touching the
process-wide singletons); `get_stt()`/`get_vad()`/`get_tts()` are the
`@lru_cache`d, process-wide instances `entrypoint.py` calls — constructed
once per worker process and reused across every call it handles, the same
"stateless factory, not per-call state" contract LiveKit's own plugin
architecture expects (an `STT`/`VAD`/`TTS` plugin instance opens a fresh
per-connection stream/inference session each time `Agent`/`AgentSession`
needs one; it does not hold call-specific state itself).

All three providers stay `None`-able, not a hard crash, when they can't
be built — same "unconfigured is a valid, explicitly-logged state"
contract `rag/retriever.py:build_retriever` established for an unset
`RAG_DOCS_DIR`, and `voice/agent.py:build_agent()` already applies to its
own `stt`/`tts`/`vad` parameters. A voice call with no `DEEPGRAM_API_KEY`/
`CARTESIA_API_KEY` configured should log a clear warning and keep running
(still speechless/deaf, same as before each phase), not crash
`entrypoint()`.
"""

from __future__ import annotations

from functools import lru_cache

from livekit.agents import stt as lk_stt
from livekit.agents import tts as lk_tts
from livekit.agents import vad as lk_vad
from livekit.plugins import cartesia, deepgram, silero

from voice_rag.config import Settings, get_settings
from voice_rag.utils.logging import get_logger
from voice_rag.voice.config import VoiceConfig

logger = get_logger(__name__)

# Deepgram's own documented default (25ms) -- already the low-latency
# choice; made explicit here (rather than left implicit) per this task's
# "favor low-latency turn detection" requirement, the same "explicit over
# inherited" posture ADR 0009 took for `interruptions_enabled=True`.
_DEEPGRAM_ENDPOINTING_MS = 25


def build_stt(settings: Settings | None = None) -> lk_stt.STT | None:
    """Construct a `deepgram.STT` from `Settings`, or `None` if no API key
    is configured (a valid, logged state — see module docstring).

    Config choices, all explicit rather than relied-on-as-default:
    - `model`/`language`: from `Settings` (`DEEPGRAM_MODEL`/
      `DEEPGRAM_LANGUAGE`, default `"nova-3"`/`"en-US"`).
    - `interim_results=True`: required for `metrics.py`'s STT
      first-partial/final latency tracking to have a first partial to
      measure from at all.
    - `endpointing_ms=25`: Deepgram's own low-latency default, named
      explicitly (see `_DEEPGRAM_ENDPOINTING_MS` above).
    - `punctuate=True`: SDK default; the SDK's own docstring notes the
      turn detector works better with punctuation, so this stays on
      rather than being an accidental omission.
    """
    settings = settings or get_settings()
    if not settings.deepgram_api_key:
        logger.warning(
            "build_stt: DEEPGRAM_API_KEY not set -- STT stays unconfigured, "
            "same contract as agent.py:build_agent()'s stt=None state"
        )
        return None
    logger.info(
        "build_stt: deepgram.STT model=%s language=%s endpointing_ms=%d",
        settings.deepgram_model,
        settings.deepgram_language,
        _DEEPGRAM_ENDPOINTING_MS,
    )
    return deepgram.STT(
        model=settings.deepgram_model,
        language=settings.deepgram_language,
        api_key=settings.deepgram_api_key,
        interim_results=True,
        endpointing_ms=_DEEPGRAM_ENDPOINTING_MS,
        punctuate=True,
    )


@lru_cache
def get_stt() -> lk_stt.STT | None:
    """Process-wide `deepgram.STT` singleton — see module docstring."""
    return build_stt()


def build_vad(config: VoiceConfig | None = None) -> lk_vad.VAD | None:
    """Construct a `silero.VAD` from `VoiceConfig`'s `vad_*` fields (see
    `config.py` for their defaults/reasoning). Silero needs no API key
    (a local ONNX model, bundled with `livekit-plugins-silero`) so this
    only returns `None` if the model genuinely fails to load — caught and
    logged rather than crashing `entrypoint()`, the same fail-soft posture
    `build_stt()` takes for a missing key.
    """
    config = config or VoiceConfig.from_env()
    logger.info(
        "build_vad: silero.VAD min_speech_duration=%.2fs min_silence_duration=%.2fs "
        "activation_threshold=%.2f",
        config.vad_min_speech_duration_seconds,
        config.vad_min_silence_duration_seconds,
        config.vad_activation_threshold,
    )
    try:
        return silero.VAD.load(
            min_speech_duration=config.vad_min_speech_duration_seconds,
            min_silence_duration=config.vad_min_silence_duration_seconds,
            prefix_padding_duration=config.vad_prefix_padding_duration_seconds,
            activation_threshold=config.vad_activation_threshold,
        )
    except Exception:
        logger.exception("build_vad: silero.VAD.load() failed -- VAD stays unconfigured")
        return None


@lru_cache
def get_vad() -> lk_vad.VAD | None:
    """Process-wide `silero.VAD` singleton — see module docstring."""
    return build_vad()


def build_tts(settings: Settings | None = None) -> lk_tts.TTS | None:
    """Construct a `cartesia.TTS` from `Settings`, or `None` if no API key
    is configured (a valid, logged state — see module docstring).

    Config choices, all explicit rather than relied-on-as-default:
    - `model`: from `Settings.cartesia_model` (`CARTESIA_MODEL`, default
      `"sonic-3"` — corrected from Phase 0's `"sonic-english"` guess,
      which is not a valid model for the installed plugin; see ADR 0012).
    - `voice`: only passed when `Settings.cartesia_voice_id` is actually
      set — otherwise omitted so the SDK's own default voice applies,
      the same "explicit only when configured" posture `build_stt()`
      takes for `api_key`.

    No `try`/`except` here (unlike `build_vad()`): like `deepgram.STT()`,
    `cartesia.TTS()` does no network I/O at construction time — it only
    raises on a missing API key, already prevented by the precondition
    check below.
    """
    settings = settings or get_settings()
    if not settings.cartesia_api_key:
        logger.warning(
            "build_tts: CARTESIA_API_KEY not set -- TTS stays unconfigured, "
            "same contract as agent.py:build_agent()'s tts=None state"
        )
        return None
    logger.info(
        "build_tts: cartesia.TTS model=%s voice=%s",
        settings.cartesia_model,
        settings.cartesia_voice_id or "<sdk default>",
    )
    if settings.cartesia_voice_id:
        return cartesia.TTS(
            api_key=settings.cartesia_api_key,
            model=settings.cartesia_model,
            voice=settings.cartesia_voice_id,
        )
    return cartesia.TTS(
        api_key=settings.cartesia_api_key,
        model=settings.cartesia_model,
    )


@lru_cache
def get_tts() -> lk_tts.TTS | None:
    """Process-wide `cartesia.TTS` singleton — see module docstring."""
    return build_tts()
