"""Unit tests for `voice/providers.py`. Per the task's explicit ask
("mocking the Deepgram/Silero/Cartesia plugin interfaces"), `deepgram.STT`/
`silero.VAD.load`/`cartesia.TTS` are patched here — this file checks that
this project's own config is loaded and passed through correctly, not
that the plugins themselves work (that's `livekit-plugins-deepgram`/
`livekit-plugins-silero`/`livekit-plugins-cartesia`'s own test suite's
job).
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pytest

import voice_rag.voice.providers as providers_module
from voice_rag.config import Settings
from voice_rag.voice.config import VoiceConfig
from voice_rag.voice.providers import build_stt, build_tts, build_vad, get_stt, get_tts, get_vad


def _settings(**overrides: object) -> Settings:
    return Settings(**overrides)


# -- build_stt() --


def test_build_stt_returns_none_and_warns_when_no_api_key(caplog):
    settings = _settings(deepgram_api_key=None)
    with caplog.at_level(logging.WARNING, logger="voice_rag.voice.providers"):
        result = build_stt(settings)
    assert result is None
    assert any("DEEPGRAM_API_KEY not set" in r.message for r in caplog.records)


def test_build_stt_constructs_deepgram_stt_with_the_configured_model(monkeypatch):
    fake_stt_cls = MagicMock()
    monkeypatch.setattr(providers_module.deepgram, "STT", fake_stt_cls)

    settings = _settings(
        deepgram_api_key="dg-test-key", deepgram_model="nova-3", deepgram_language="en-US"
    )
    build_stt(settings)

    fake_stt_cls.assert_called_once_with(
        model="nova-3",
        language="en-US",
        api_key="dg-test-key",
        interim_results=True,
        endpointing_ms=25,
        punctuate=True,
    )


def test_build_stt_favors_low_latency_endpointing(monkeypatch):
    """`endpointing_ms=25` is Deepgram's own low-latency default, made
    explicit per this task's "favor low-latency turn detection" ask --
    assert the literal number so a regression can't silently raise it."""
    fake_stt_cls = MagicMock()
    monkeypatch.setattr(providers_module.deepgram, "STT", fake_stt_cls)
    build_stt(_settings(deepgram_api_key="dg-test-key"))
    assert fake_stt_cls.call_args.kwargs["endpointing_ms"] == 25
    assert fake_stt_cls.call_args.kwargs["interim_results"] is True


def test_get_stt_is_a_cached_singleton(monkeypatch):
    fake_stt_cls = MagicMock()
    monkeypatch.setattr(providers_module.deepgram, "STT", fake_stt_cls)
    monkeypatch.setattr(
        providers_module, "get_settings", lambda: _settings(deepgram_api_key="dg-test-key")
    )
    get_stt.cache_clear()
    try:
        first = get_stt()
        second = get_stt()
        assert first is second
        fake_stt_cls.assert_called_once()
    finally:
        get_stt.cache_clear()


# -- build_vad() --


def test_build_vad_constructs_silero_vad_with_the_configured_tuning(monkeypatch):
    fake_load = MagicMock()
    monkeypatch.setattr(providers_module.silero.VAD, "load", fake_load)

    config = VoiceConfig(
        vad_min_speech_duration_seconds=0.05,
        vad_min_silence_duration_seconds=0.35,
        vad_activation_threshold=0.5,
        vad_prefix_padding_duration_seconds=0.5,
    )
    build_vad(config)

    fake_load.assert_called_once_with(
        min_speech_duration=0.05,
        min_silence_duration=0.35,
        prefix_padding_duration=0.5,
        activation_threshold=0.5,
    )


def test_build_vad_favors_low_latency_silence_detection(monkeypatch):
    """`vad_min_silence_duration_seconds` defaults below Silero's own 0.55s
    default -- assert the literal number actually reaches `VAD.load()`."""
    fake_load = MagicMock()
    monkeypatch.setattr(providers_module.silero.VAD, "load", fake_load)
    build_vad(VoiceConfig())
    assert fake_load.call_args.kwargs["min_silence_duration"] == 0.35


def test_build_vad_returns_none_and_logs_when_load_fails(monkeypatch, caplog):
    def _raise(**kwargs):
        raise RuntimeError("simulated onnxruntime failure")

    monkeypatch.setattr(providers_module.silero.VAD, "load", _raise)
    with caplog.at_level(logging.ERROR, logger="voice_rag.voice.providers"):
        result = build_vad(VoiceConfig())
    assert result is None
    assert any("silero.VAD.load() failed" in r.message for r in caplog.records)


def test_get_vad_is_a_cached_singleton(monkeypatch):
    fake_load = MagicMock()
    monkeypatch.setattr(providers_module.silero.VAD, "load", fake_load)
    get_vad.cache_clear()
    try:
        first = get_vad()
        second = get_vad()
        assert first is second
        fake_load.assert_called_once()
    finally:
        get_vad.cache_clear()


@pytest.mark.asyncio
async def test_real_silero_vad_load_still_works():
    """One test against the REAL plugin (no mocking) — proves the config
    fields actually map onto valid `silero.VAD.load()` kwargs, not just
    onto whatever a mock accepts. Silero needs no credentials/network."""
    from livekit.agents import vad as lk_vad

    vad = build_vad(VoiceConfig())
    assert isinstance(vad, lk_vad.VAD)


# -- build_tts() --


def test_build_tts_returns_none_and_warns_when_no_api_key(caplog):
    settings = _settings(cartesia_api_key=None)
    with caplog.at_level(logging.WARNING, logger="voice_rag.voice.providers"):
        result = build_tts(settings)
    assert result is None
    assert any("CARTESIA_API_KEY not set" in r.message for r in caplog.records)


def test_build_tts_constructs_cartesia_tts_with_the_configured_model(monkeypatch):
    fake_tts_cls = MagicMock()
    monkeypatch.setattr(providers_module.cartesia, "TTS", fake_tts_cls)

    settings = _settings(cartesia_api_key="ct-test-key", cartesia_model="sonic-3")
    build_tts(settings)

    fake_tts_cls.assert_called_once_with(
        api_key="ct-test-key",
        model="sonic-3",
    )


def test_build_tts_default_model_is_sonic3_not_the_stale_sonic_english(monkeypatch):
    """Phase 0 guessed `"sonic-english"` before the plugin was ever
    installed; it isn't a valid `TTSModels` value for the installed
    package (confirmed by inspection, ADR 0012). Assert the corrected
    literal so a regression can't silently reintroduce the stale guess."""
    fake_tts_cls = MagicMock()
    monkeypatch.setattr(providers_module.cartesia, "TTS", fake_tts_cls)
    build_tts(_settings(cartesia_api_key="ct-test-key"))
    assert fake_tts_cls.call_args.kwargs["model"] == "sonic-3"


def test_build_tts_passes_voice_only_when_configured(monkeypatch):
    fake_tts_cls = MagicMock()
    monkeypatch.setattr(providers_module.cartesia, "TTS", fake_tts_cls)

    build_tts(_settings(cartesia_api_key="ct-test-key", cartesia_voice_id=None))
    assert "voice" not in fake_tts_cls.call_args.kwargs

    fake_tts_cls.reset_mock()
    build_tts(_settings(cartesia_api_key="ct-test-key", cartesia_voice_id="voice-123"))
    assert fake_tts_cls.call_args.kwargs["voice"] == "voice-123"


def test_get_tts_is_a_cached_singleton(monkeypatch):
    fake_tts_cls = MagicMock()
    monkeypatch.setattr(providers_module.cartesia, "TTS", fake_tts_cls)
    monkeypatch.setattr(
        providers_module, "get_settings", lambda: _settings(cartesia_api_key="ct-test-key")
    )
    get_tts.cache_clear()
    try:
        first = get_tts()
        second = get_tts()
        assert first is second
        fake_tts_cls.assert_called_once()
    finally:
        get_tts.cache_clear()
