"""Unit tests for `voice/metrics.py`. `VoiceMetricsTracker` doesn't touch
`AgentSession` itself (`session.py` does that wiring) — these tests call
its handler methods directly with plain values, no LiveKit types needed.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import pytest

from voice_rag.voice.metrics import VoiceMetricsTracker, VoiceTurnMetrics


def _assistant_item(**metrics: object) -> SimpleNamespace:
    """A minimal stand-in for `livekit.agents.llm.ChatMessage` -- only
    `.metrics` (a plain dict, matching `MetricsReport`'s `TypedDict`
    shape) is read by `on_conversation_item_added()`, so a real SDK type
    isn't needed here, matching this file's own "no LiveKit types needed"
    convention."""
    return SimpleNamespace(role="assistant", metrics=metrics)


def test_summary_is_empty_before_any_turn_completes():
    tracker = VoiceMetricsTracker(session_id="s1")
    assert tracker.summary() == {
        "count": 0,
        "mean_ms": 0.0,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
        "max_ms": 0.0,
    }
    assert tracker.completed_turns() == []


def test_thinking_to_speaking_records_one_completed_turn():
    tracker = VoiceMetricsTracker(session_id="s1")
    tracker.on_agent_state_changed("idle", "thinking")
    time.sleep(0.01)
    tracker.on_agent_state_changed("thinking", "speaking")

    turns = tracker.completed_turns()
    assert len(turns) == 1
    assert turns[0].is_complete()
    assert turns[0].thinking_duration_ms > 0


def test_speaking_without_a_prior_thinking_state_is_not_recorded():
    """No `thinking` state seen yet (e.g. the very first `agent_state_changed`
    event of a session) -- must not crash or fabricate a duration."""
    tracker = VoiceMetricsTracker(session_id="s1")
    tracker.on_agent_state_changed("initializing", "idle")
    tracker.on_agent_state_changed("idle", "listening")
    assert tracker.completed_turns() == []


def test_multiple_turns_accumulate():
    tracker = VoiceMetricsTracker(session_id="s1")
    for _ in range(3):
        tracker.on_agent_state_changed("idle", "thinking")
        time.sleep(0.005)
        tracker.on_agent_state_changed("thinking", "speaking")
        tracker.on_agent_state_changed("speaking", "idle")

    turns = tracker.completed_turns()
    assert len(turns) == 3
    summary = tracker.summary()
    assert summary["count"] == 3
    assert summary["mean_ms"] > 0


def test_within_budget_logged_as_info_not_warning(caplog):
    tracker = VoiceMetricsTracker(session_id="s1", thinking_budget_ms=10_000)
    with caplog.at_level(logging.WARNING, logger="voice_rag.voice.metrics"):
        tracker.on_agent_state_changed("idle", "thinking")
        tracker.on_agent_state_changed("thinking", "speaking")
    assert not any("exceeded" in r.message for r in caplog.records)


def test_budget_breach_logs_a_warning(caplog):
    tracker = VoiceMetricsTracker(session_id="s1", thinking_budget_ms=0.0)
    with caplog.at_level(logging.WARNING, logger="voice_rag.voice.metrics"):
        tracker.on_agent_state_changed("idle", "thinking")
        time.sleep(0.001)
        tracker.on_agent_state_changed("thinking", "speaking")
    assert any("exceeded" in r.message for r in caplog.records)


def test_user_speaking_mid_turn_logs_a_possible_barge_in(caplog):
    tracker = VoiceMetricsTracker(session_id="s1")
    tracker.on_agent_state_changed("idle", "thinking")
    with caplog.at_level(logging.INFO, logger="voice_rag.voice.metrics"):
        tracker.on_user_state_changed("listening", "speaking")
    assert any("possible_barge_in" in r.message for r in caplog.records)


def test_stt_summary_is_empty_before_any_transcript_arrives():
    tracker = VoiceMetricsTracker(session_id="s1")
    assert tracker.stt_summary() == {
        "count": 0,
        "mean_ms": 0.0,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
        "max_ms": 0.0,
    }


def test_first_partial_then_final_records_one_stt_latency(caplog):
    tracker = VoiceMetricsTracker(session_id="s1")
    with caplog.at_level(logging.INFO, logger="voice_rag.voice.metrics"):
        tracker.on_user_input_transcribed(is_final=False)
        time.sleep(0.01)
        tracker.on_user_input_transcribed(is_final=True)

    summary = tracker.stt_summary()
    assert summary["count"] == 1
    assert summary["p50_ms"] > 0
    assert any("voice_stt_first_partial" in r.message for r in caplog.records)
    assert any("voice_stt_partial_to_final_ms" in r.message for r in caplog.records)


def test_multiple_interim_events_only_start_the_clock_once():
    """Several interim results can arrive before the final one (Deepgram
    streams more than one) -- only the *first* should mark the start of
    the measured window, not the last."""
    tracker = VoiceMetricsTracker(session_id="s1")
    tracker.on_user_input_transcribed(is_final=False)
    first_start = tracker._stt_partial_started_at
    tracker.on_user_input_transcribed(is_final=False)
    assert tracker._stt_partial_started_at == first_start


def test_final_without_a_prior_partial_does_not_crash_or_record():
    tracker = VoiceMetricsTracker(session_id="s1")
    tracker.on_user_input_transcribed(is_final=True)
    assert tracker.stt_summary()["count"] == 0


def test_stt_within_budget_logged_as_info_not_warning(caplog):
    tracker = VoiceMetricsTracker(session_id="s1", stt_budget_ms=10_000)
    with caplog.at_level(logging.WARNING, logger="voice_rag.voice.metrics"):
        tracker.on_user_input_transcribed(is_final=False)
        tracker.on_user_input_transcribed(is_final=True)
    assert not any("exceeded" in r.message for r in caplog.records)


def test_stt_budget_breach_logs_a_warning(caplog):
    tracker = VoiceMetricsTracker(session_id="s1", stt_budget_ms=0.0)
    with caplog.at_level(logging.WARNING, logger="voice_rag.voice.metrics"):
        tracker.on_user_input_transcribed(is_final=False)
        time.sleep(0.001)
        tracker.on_user_input_transcribed(is_final=True)
    assert any("voice_stt_latency_exceeded" in r.message for r in caplog.records)


def test_stt_latency_resets_between_turns():
    tracker = VoiceMetricsTracker(session_id="s1")
    for _ in range(3):
        tracker.on_user_input_transcribed(is_final=False)
        time.sleep(0.001)
        tracker.on_user_input_transcribed(is_final=True)
    assert tracker.stt_summary()["count"] == 3


def test_tts_summary_is_empty_before_any_assistant_turn():
    tracker = VoiceMetricsTracker(session_id="s1")
    assert tracker.tts_summary() == {
        "count": 0,
        "mean_ms": 0.0,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
        "max_ms": 0.0,
    }


def test_assistant_item_with_tts_ttfb_records_one_tts_latency(caplog):
    tracker = VoiceMetricsTracker(session_id="s1")
    with caplog.at_level(logging.INFO, logger="voice_rag.voice.metrics"):
        tracker.on_conversation_item_added(_assistant_item(tts_node_ttfb=0.045))

    summary = tracker.tts_summary()
    assert summary["count"] == 1
    assert summary["p50_ms"] == pytest.approx(45.0)
    assert any("voice_tts_first_audio_ms" in r.message for r in caplog.records)


def test_user_item_is_ignored():
    tracker = VoiceMetricsTracker(session_id="s1")
    tracker.on_conversation_item_added(SimpleNamespace(role="user", metrics={}))
    assert tracker.tts_summary()["count"] == 0


def test_assistant_item_with_no_metrics_does_not_crash_or_record():
    """FAST/TOOL routes (no TTS involved, or `tts=None`) leave `.metrics`
    empty -- nothing to extract, not an error."""
    tracker = VoiceMetricsTracker(session_id="s1")
    tracker.on_conversation_item_added(_assistant_item())
    assert tracker.tts_summary()["count"] == 0


def test_agent_handoff_item_is_ignored():
    """`conversation_item_added.item` can be an `AgentHandoff`, which has
    no `.metrics` at all -- must not raise."""
    tracker = VoiceMetricsTracker(session_id="s1")
    tracker.on_conversation_item_added(SimpleNamespace())
    assert tracker.tts_summary()["count"] == 0


def test_tts_within_budget_logged_as_info_not_warning(caplog):
    tracker = VoiceMetricsTracker(session_id="s1", tts_budget_ms=10_000)
    with caplog.at_level(logging.WARNING, logger="voice_rag.voice.metrics"):
        tracker.on_conversation_item_added(_assistant_item(tts_node_ttfb=0.045))
    assert not any("exceeded" in r.message for r in caplog.records)


def test_tts_budget_breach_logs_a_warning(caplog):
    tracker = VoiceMetricsTracker(session_id="s1", tts_budget_ms=1.0)
    with caplog.at_level(logging.WARNING, logger="voice_rag.voice.metrics"):
        tracker.on_conversation_item_added(_assistant_item(tts_node_ttfb=0.5))
    assert any("voice_tts_latency_exceeded" in r.message for r in caplog.records)


def test_tts_latencies_accumulate_across_turns():
    tracker = VoiceMetricsTracker(session_id="s1")
    for seconds in (0.02, 0.03, 0.04):
        tracker.on_conversation_item_added(_assistant_item(tts_node_ttfb=seconds))
    assert tracker.tts_summary()["count"] == 3


# -- Phase 13: record_graph_latency() / consolidated total_response_ms --


def test_total_response_summary_is_empty_before_any_turn_consolidates():
    tracker = VoiceMetricsTracker(session_id="s1")
    assert tracker.total_response_summary() == {
        "count": 0,
        "mean_ms": 0.0,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
        "max_ms": 0.0,
    }


def test_graph_latency_with_no_stt_or_tts_yet_still_consolidates_on_conversation_item(caplog):
    """Even with no STT latency recorded (stt_final_ms defaults to 0.0,
    e.g. a final transcript with no interim seen first) and no matching
    pending graph latency being required to be complete, a `tts_node_ttfb`
    arriving after `record_graph_latency()` produces one consolidated
    summary line."""
    tracker = VoiceMetricsTracker(session_id="s1")
    tracker.record_graph_latency({"router": 0.5, "retrieval": 12.0, "llm_ttft": 80.0})

    with caplog.at_level(logging.INFO, logger="voice_rag.voice.metrics"):
        tracker.on_conversation_item_added(_assistant_item(tts_node_ttfb=0.03))

    assert any("voice_turn_latency_summary" in r.message for r in caplog.records)
    summary = tracker.total_response_summary()
    assert summary["count"] == 1
    # 0 (no stt) + 0.5 + 12.0 + 80.0 + 30.0 (tts, seconds->ms) = 122.5
    assert summary["p50_ms"] == pytest.approx(122.5)
    # Pending latency is consumed, not reused by a later unrelated turn.
    assert tracker._pending_graph_latency_ms is None


def test_full_turn_consolidates_stt_and_graph_and_tts_into_total_response_ms():
    tracker = VoiceMetricsTracker(session_id="s1")
    tracker.on_user_input_transcribed(is_final=False)
    time.sleep(0.005)
    tracker.on_user_input_transcribed(is_final=True)
    stt_ms = tracker.stt_summary()["p50_ms"]
    assert stt_ms > 0

    tracker.record_graph_latency({"router": 1.0, "retrieval": 10.0, "llm_ttft": 50.0})
    tracker.on_conversation_item_added(_assistant_item(tts_node_ttfb=0.02))

    summary = tracker.total_response_summary()
    assert summary["count"] == 1
    assert summary["p50_ms"] == pytest.approx(stt_ms + 1.0 + 10.0 + 50.0 + 20.0)


def test_conversation_item_with_no_pending_graph_latency_does_not_consolidate():
    """A TTS event with nothing recorded via `record_graph_latency()` first
    (e.g. `record_graph_latency()` never called because no metrics tracker
    was wired) must not fabricate a total -- `tts_summary()` still records
    the raw TTS latency either way (unchanged, pre-existing behavior)."""
    tracker = VoiceMetricsTracker(session_id="s1")
    tracker.on_conversation_item_added(_assistant_item(tts_node_ttfb=0.03))
    assert tracker.tts_summary()["count"] == 1
    assert tracker.total_response_summary()["count"] == 0


def test_total_response_budget_breach_logs_a_warning(caplog):
    tracker = VoiceMetricsTracker(session_id="s1", total_response_budget_ms=1.0)
    tracker.record_graph_latency({"router": 1.0, "retrieval": 10.0, "llm_ttft": 50.0})
    with caplog.at_level(logging.WARNING, logger="voice_rag.voice.metrics"):
        tracker.on_conversation_item_added(_assistant_item(tts_node_ttfb=0.02))
    assert any("voice_turn_latency_exceeded" in r.message for r in caplog.records)


def test_total_response_within_budget_logged_as_info_not_warning(caplog):
    tracker = VoiceMetricsTracker(session_id="s1", total_response_budget_ms=10_000)
    tracker.record_graph_latency({"router": 1.0, "retrieval": 10.0, "llm_ttft": 50.0})
    with caplog.at_level(logging.WARNING, logger="voice_rag.voice.metrics"):
        tracker.on_conversation_item_added(_assistant_item(tts_node_ttfb=0.02))
    assert not any("voice_turn_latency_exceeded" in r.message for r in caplog.records)


def test_voice_turn_metrics_is_complete_reflects_duration_presence():
    incomplete = VoiceTurnMetrics(session_id="s1", thinking_started_at=1.0)
    assert incomplete.is_complete() is False

    complete = VoiceTurnMetrics(
        session_id="s1",
        thinking_started_at=1.0,
        speaking_started_at=1.1,
        thinking_duration_ms=100.0,
    )
    assert complete.is_complete() is True
