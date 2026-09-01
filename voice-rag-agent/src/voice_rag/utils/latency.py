"""Latency budget tracking for the critical voice path.

Every stage on the hot path (STT finalization, retrieval, LLM TTFT, TTS
TTFB) must be timed and checked against its budget from
`configs/latency_budgets.yaml` / `Settings.latency_budgets`. This module is
the single place that measures and reports those numbers so budget
enforcement is consistent across the pipeline.

This is foundation-phase scaffolding: it establishes the contract
(`LatencyTracker`, `Stage`) that the real STT/RAG/LLM/TTS integrations will
call into during Phase 1. It does not yet ship alerting/export backends.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum

from voice_rag.utils.logging import get_logger

logger = get_logger(__name__)


class Stage(str, Enum):
    """Named stages on the critical voice path, in pipeline order."""

    STT_FINAL_TRANSCRIPT = "stt_final_transcript"
    ROUTER = "router"
    CACHE_LOOKUP = "cache_lookup"
    RETRIEVAL = "retrieval"
    LLM_TTFT = "llm_ttft"
    TTS_TTFB = "tts_ttfb"
    TOOL_EXECUTION = "tool_execution"


@dataclass
class StageResult:
    stage: Stage
    duration_ms: float
    budget_ms: int
    within_budget: bool


@dataclass
class LatencyTracker:
    """Tracks elapsed time per stage for a single conversational turn.

    Usage:
        tracker = LatencyTracker(budgets=settings.latency_budgets)
        with tracker.measure(Stage.RETRIEVAL):
            ...do retrieval...
        tracker.total_ttfa_ms()
    """

    budgets: "LatencyBudgets"  # noqa: F821 - forward ref, see config.py
    _results: list[StageResult] = field(default_factory=list)
    _turn_start: float = field(default_factory=time.monotonic)

    class _StageTimer:
        def __init__(self, tracker: "LatencyTracker", stage: Stage, budget_ms: int):
            self._tracker = tracker
            self._stage = stage
            self._budget_ms = budget_ms
            self._start = 0.0

        def __enter__(self) -> "LatencyTracker._StageTimer":
            self._start = time.monotonic()
            return self

        def __exit__(self, *_exc_info: object) -> None:
            duration_ms = (time.monotonic() - self._start) * 1000
            within_budget = duration_ms <= self._budget_ms
            result = StageResult(
                stage=self._stage,
                duration_ms=duration_ms,
                budget_ms=self._budget_ms,
                within_budget=within_budget,
            )
            self._tracker._results.append(result)
            if not within_budget:
                logger.warning(
                    "latency budget exceeded stage=%s duration_ms=%.1f budget_ms=%d",
                    self._stage.value,
                    duration_ms,
                    self._budget_ms,
                )

    def measure(self, stage: Stage) -> "LatencyTracker._StageTimer":
        budget_map = {
            Stage.STT_FINAL_TRANSCRIPT: self.budgets.stt_final_transcript_ms,
            Stage.ROUTER: self.budgets.router_ms,
            Stage.CACHE_LOOKUP: self.budgets.cache_lookup_ms,
            Stage.RETRIEVAL: self.budgets.retrieval_ms,
            Stage.LLM_TTFT: self.budgets.llm_ttft_ms,
            Stage.TTS_TTFB: self.budgets.tts_ttfb_ms,
            Stage.TOOL_EXECUTION: self.budgets.tool_execution_ms,
        }
        return self._StageTimer(self, stage, budget_map[stage])

    def total_elapsed_ms(self) -> float:
        return (time.monotonic() - self._turn_start) * 1000

    def within_ttfa_budget(self) -> bool:
        return self.total_elapsed_ms() <= self.budgets.total_ttfa_ms

    def results(self) -> list[StageResult]:
        return list(self._results)
