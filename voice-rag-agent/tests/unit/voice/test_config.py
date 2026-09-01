import pytest
from pydantic import ValidationError

from voice_rag.voice.config import VoiceConfig


def test_defaults_are_valid():
    config = VoiceConfig()
    assert config.interruptions_enabled is True
    assert config.turn_detection == "stt"


def test_vad_defaults_favor_low_latency_turn_detection():
    """Phase 10 (ADR 0010): `vad_min_silence_duration_seconds` and
    `endpointing_min_delay_seconds` were both deliberately lowered below
    their SDK defaults (0.55s/0.5s) toward this task's "low-latency turn
    detection" requirement -- assert the actual numbers, not just that
    they're valid, so a regression can't silently creep the defaults back
    up."""
    config = VoiceConfig()
    assert config.vad_min_speech_duration_seconds == 0.05
    assert config.vad_min_silence_duration_seconds == 0.35
    assert config.vad_activation_threshold == 0.5
    assert config.vad_prefix_padding_duration_seconds == 0.5
    assert config.endpointing_min_delay_seconds == 0.3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"interruption_min_duration_seconds": -1},
        {"interruption_min_words": -1},
        {"endpointing_min_delay_seconds": 0},
        {"endpointing_min_delay_seconds": -1},
        {"endpointing_max_delay_seconds": 0.1, "endpointing_min_delay_seconds": 0.5},
        {"vad_min_speech_duration_seconds": -1},
        {"vad_min_silence_duration_seconds": 0},
        {"vad_min_silence_duration_seconds": -1},
        {"vad_activation_threshold": 0},
        {"vad_activation_threshold": 1.5},
        {"vad_prefix_padding_duration_seconds": -1},
    ],
)
def test_rejects_invalid_values(kwargs):
    with pytest.raises(ValidationError):
        VoiceConfig(**kwargs)


def test_from_env_reads_overrides(monkeypatch):
    monkeypatch.setenv("VOICE_INTERRUPTIONS_ENABLED", "false")
    monkeypatch.setenv("VOICE_INTERRUPTION_MODE", "vad")
    monkeypatch.setenv("VOICE_INTERRUPTION_MIN_DURATION_SECONDS", "1.5")
    monkeypatch.setenv("VOICE_INTERRUPTION_MIN_WORDS", "2")
    monkeypatch.setenv("VOICE_TURN_DETECTION", "vad")
    monkeypatch.setenv("VOICE_ENDPOINTING_MIN_DELAY_SECONDS", "0.3")
    monkeypatch.setenv("VOICE_ENDPOINTING_MAX_DELAY_SECONDS", "5.0")
    monkeypatch.setenv("VOICE_PREEMPTIVE_GENERATION_ENABLED", "false")
    monkeypatch.setenv("VOICE_DEFAULT_NAMESPACE", "tenant-a")
    monkeypatch.setenv("VOICE_VAD_MIN_SPEECH_DURATION_SECONDS", "0.1")
    monkeypatch.setenv("VOICE_VAD_MIN_SILENCE_DURATION_SECONDS", "0.6")
    monkeypatch.setenv("VOICE_VAD_ACTIVATION_THRESHOLD", "0.7")
    monkeypatch.setenv("VOICE_VAD_PREFIX_PADDING_DURATION_SECONDS", "0.25")

    config = VoiceConfig.from_env()

    assert config.interruptions_enabled is False
    assert config.interruption_mode == "vad"
    assert config.interruption_min_duration_seconds == 1.5
    assert config.interruption_min_words == 2
    assert config.turn_detection == "vad"
    assert config.endpointing_min_delay_seconds == 0.3
    assert config.endpointing_max_delay_seconds == 5.0
    assert config.preemptive_generation_enabled is False
    assert config.default_namespace == "tenant-a"
    assert config.vad_min_speech_duration_seconds == 0.1
    assert config.vad_min_silence_duration_seconds == 0.6
    assert config.vad_activation_threshold == 0.7
    assert config.vad_prefix_padding_duration_seconds == 0.25


def test_from_env_falls_back_to_defaults_when_unset(monkeypatch):
    for var in (
        "VOICE_INTERRUPTIONS_ENABLED",
        "VOICE_INTERRUPTION_MODE",
        "VOICE_TURN_DETECTION",
        "VOICE_DEFAULT_NAMESPACE",
    ):
        monkeypatch.delenv(var, raising=False)
    assert VoiceConfig.from_env() == VoiceConfig()
