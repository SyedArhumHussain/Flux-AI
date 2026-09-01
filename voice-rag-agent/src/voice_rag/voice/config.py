"""Voice-layer configuration — mirrors `cache/config.py:CacheConfig`'s
shape and `from_env()` convention deliberately: independent of
`voice_rag.config.Settings` for the same reason (stays importable/
testable without the full app config stack; bridged to `Settings` at the
call site — see `entrypoint.py`).

Barge-in/endpointing values default to the `livekit-agents` SDK's own
documented defaults (`livekit.agents.voice.agent_session.InterruptionOptions`/
`EndpointingOptions` docstrings, 1.7.0) rather than an arbitrary guess —
this project has no real call data yet to tune them empirically (same
"reasoned, not load-tested" category ADR 0005/0008 already flag for real
LLM TTFT and tool timeouts). `interruptions_enabled=True` is the one
posture decision made explicitly here, not left to the SDK default: a
voice agent that can't be interrupted fails the task's "robust
interruption handling (barge-in)" requirement by construction.

**Phase 10** (`docs/adr/0010-deepgram-stt-silero-vad.md`) added the
`vad_*` fields below (Silero VAD's own tunables, sourced from
`livekit.plugins.silero.VAD.load`'s documented defaults the same way the
pre-existing fields source `InterruptionOptions`/`EndpointingOptions`)
and lowered `endpointing_min_delay_seconds` from the SDK's 0.5s default
to 0.3s — both explicit, directed moves toward this task's "favor
low-latency turn detection" requirement, not a blanket re-tune of every
knob in this file. See `voice/providers.py:build_vad()` for where these
are actually consumed.
"""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, model_validator

InterruptionMode = Literal["adaptive", "vad"]
TurnDetectionMode = Literal["stt", "vad", "realtime_llm", "manual"]


class VoiceConfig(BaseModel):
    """Tunable knobs for the LiveKit `AgentSession` (`session.py`)."""

    # -- Interruption handling (barge-in) --
    interruptions_enabled: bool = True
    # None = let the SDK auto-detect the best available strategy (it picks
    # "adaptive" when a turn-detection model is configured, "vad" otherwise)
    # -- see InterruptionOptions.mode's docstring.
    interruption_mode: InterruptionMode | None = None
    interruption_min_duration_seconds: float = 0.5
    interruption_min_words: int = 0
    discard_audio_if_uninterruptible: bool = True

    # -- Endpointing (when is the caller's turn considered finished) --
    # None = let AgentSession auto-select based on what STT/VAD is configured.
    # "stt" (not "vad") stays the default even after Phase 10 wires a real
    # VAD: Deepgram's own low-latency finality signal (endpointing_ms=25,
    # see providers.py) is a more accurate turn-end signal than audio-only
    # silence detection, per LiveKit's own guidance — VAD is still required
    # and still used (speech-start/interruption gating), just not as the
    # primary turn-detection strategy. See ADR 0010.
    turn_detection: TurnDetectionMode | None = "stt"
    # Lowered 0.5s -> 0.3s in Phase 10 (ADR 0010) -- a direct, explicit move
    # toward this project's sub-500ms TTFA target now that a real STT/VAD
    # pair exists to make a shorter wait meaningful; still "reasoned, not
    # load-tested" (no real call data yet), same category as every other
    # value in this file.
    endpointing_min_delay_seconds: float = 0.3
    endpointing_max_delay_seconds: float = 3.0

    # -- Preemptive generation (start the LLM before endpointing confirms
    # the turn is over, cancel if the caller keeps talking) --
    preemptive_generation_enabled: bool = True

    # -- Voice Activity Detection (Silero, see providers.py:build_vad()) --
    # Phase 10 (ADR 0010). Defaults sourced from `silero.VAD.load`'s own
    # documented defaults (1.7.0), with `min_silence_duration_seconds`
    # deliberately lowered -- see its own comment below.
    vad_min_speech_duration_seconds: float = 0.05  # SDK default; already low-latency
    # Lowered from the SDK's 0.55s default: this is the main VAD-side lever
    # for "favor low-latency turn detection" (the task's explicit ask) --
    # shorter silence-before-"speech ended" means AgentSession's own
    # endpointing logic gets VAD's signal sooner. Traded-off cost: a higher
    # chance of a VAD-level false "speech ended" during a natural mid-
    # sentence pause; no real call data yet to load-test that trade-off
    # (same "reasoned, not load-tested" category as everything else here).
    vad_min_silence_duration_seconds: float = 0.35
    vad_activation_threshold: float = 0.5  # SDK default; no directed reason to move this yet
    # SDK default; doesn't affect turn-*end* latency (only how much audio
    # is kept before a detected speech onset), so left untouched here.
    vad_prefix_padding_duration_seconds: float = 0.5

    # -- Tenant/namespace isolation, threaded into the LangGraph adapter
    # (see adapter.py) so multi-tier caching (ADR 0007) still isolates
    # correctly for voice-originated turns.
    default_namespace: str | None = None

    @model_validator(mode="after")
    def _validate(self) -> VoiceConfig:
        if self.interruption_min_duration_seconds < 0:
            raise ValueError(
                "interruption_min_duration_seconds must be >= 0, got "
                f"{self.interruption_min_duration_seconds}"
            )
        if self.interruption_min_words < 0:
            raise ValueError(
                f"interruption_min_words must be >= 0, got {self.interruption_min_words}"
            )
        if self.endpointing_min_delay_seconds <= 0:
            raise ValueError(
                "endpointing_min_delay_seconds must be positive, got "
                f"{self.endpointing_min_delay_seconds}"
            )
        if self.endpointing_max_delay_seconds < self.endpointing_min_delay_seconds:
            raise ValueError(
                "endpointing_max_delay_seconds must be >= endpointing_min_delay_seconds "
                f"({self.endpointing_max_delay_seconds} < {self.endpointing_min_delay_seconds})"
            )
        if self.vad_min_speech_duration_seconds < 0:
            raise ValueError(
                "vad_min_speech_duration_seconds must be >= 0, got "
                f"{self.vad_min_speech_duration_seconds}"
            )
        if self.vad_min_silence_duration_seconds <= 0:
            raise ValueError(
                "vad_min_silence_duration_seconds must be positive, got "
                f"{self.vad_min_silence_duration_seconds}"
            )
        if not (0 < self.vad_activation_threshold <= 1):
            raise ValueError(
                f"vad_activation_threshold must be in (0, 1], got {self.vad_activation_threshold}"
            )
        if self.vad_prefix_padding_duration_seconds < 0:
            raise ValueError(
                "vad_prefix_padding_duration_seconds must be >= 0, got "
                f"{self.vad_prefix_padding_duration_seconds}"
            )
        return self

    @classmethod
    def from_env(cls) -> VoiceConfig:
        """Build a config from environment variables, falling back to
        defaults for anything unset. Reads plain `os.environ`, same as
        `CacheConfig.from_env()`/`ToolConfig.from_env()`."""
        kwargs: dict[str, object] = {}
        if (v := os.getenv("VOICE_INTERRUPTIONS_ENABLED")) is not None:
            kwargs["interruptions_enabled"] = v.strip().lower() not in {"0", "false", "no"}
        if (v := os.getenv("VOICE_INTERRUPTION_MODE")) is not None:
            kwargs["interruption_mode"] = v
        if (v := os.getenv("VOICE_INTERRUPTION_MIN_DURATION_SECONDS")) is not None:
            kwargs["interruption_min_duration_seconds"] = float(v)
        if (v := os.getenv("VOICE_INTERRUPTION_MIN_WORDS")) is not None:
            kwargs["interruption_min_words"] = int(v)
        if (v := os.getenv("VOICE_DISCARD_AUDIO_IF_UNINTERRUPTIBLE")) is not None:
            kwargs["discard_audio_if_uninterruptible"] = v.strip().lower() not in {
                "0",
                "false",
                "no",
            }
        if (v := os.getenv("VOICE_TURN_DETECTION")) is not None:
            kwargs["turn_detection"] = v
        if (v := os.getenv("VOICE_ENDPOINTING_MIN_DELAY_SECONDS")) is not None:
            kwargs["endpointing_min_delay_seconds"] = float(v)
        if (v := os.getenv("VOICE_ENDPOINTING_MAX_DELAY_SECONDS")) is not None:
            kwargs["endpointing_max_delay_seconds"] = float(v)
        if (v := os.getenv("VOICE_PREEMPTIVE_GENERATION_ENABLED")) is not None:
            kwargs["preemptive_generation_enabled"] = v.strip().lower() not in {
                "0",
                "false",
                "no",
            }
        if (v := os.getenv("VOICE_DEFAULT_NAMESPACE")) is not None:
            kwargs["default_namespace"] = v
        if (v := os.getenv("VOICE_VAD_MIN_SPEECH_DURATION_SECONDS")) is not None:
            kwargs["vad_min_speech_duration_seconds"] = float(v)
        if (v := os.getenv("VOICE_VAD_MIN_SILENCE_DURATION_SECONDS")) is not None:
            kwargs["vad_min_silence_duration_seconds"] = float(v)
        if (v := os.getenv("VOICE_VAD_ACTIVATION_THRESHOLD")) is not None:
            kwargs["vad_activation_threshold"] = float(v)
        if (v := os.getenv("VOICE_VAD_PREFIX_PADDING_DURATION_SECONDS")) is not None:
            kwargs["vad_prefix_padding_duration_seconds"] = float(v)
        return cls(**kwargs)
