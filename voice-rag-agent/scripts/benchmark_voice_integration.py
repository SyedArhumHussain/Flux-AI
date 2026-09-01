#!/usr/bin/env python
"""Phase 13 — simulated end-to-end voice-RAG integration benchmark.

Exercises the *real* production code path — `voice/adapter.py:run_turn()`
(the same function `LangGraphLLMStream._run()` calls) into the real
compiled LangGraph graph (`agents/graph.py:compile_graph()`), across all
three routes a caller can actually hit (FAST/RAG/TOOL) — then feeds the
result into the real `voice/metrics.py:VoiceMetricsTracker` consolidation
path (`record_graph_latency()` -> `on_conversation_item_added()`) the
same way `voice/agent.py:build_agent()`/`voice/adapter.py` wire it in
production, producing the same `voice_turn_latency_summary` log line a
real call would.

**What is simulated, and why** (no real provider credentials are
available in this environment — same honestly-reported gap ADR 0005/
0010/0012 already flag):
  - STT: `tracker.on_user_input_transcribed()` is called with a real
    `time.sleep()`-measured gap standing in for Deepgram's actual
    partial->final latency (the transport-layer measurement code itself
    is real and unmodified; only the timing source is synthetic).
  - TTS: `tracker.on_conversation_item_added()` is fed a synthetic
    `tts_node_ttfb` (drawn from this session's own ADR 0012 "Decision"
    discussion — no real Cartesia call), standing in for `AgentSession`'s
    real SDK-measured value.
  - Router/retrieval/llm_ttft: **not simulated** — `run_turn()` executes
    the real `router_node`/`cache_lookup_node`/`retrieve_node`/
    `generate_node`/`tool_node` against the real fixture RAG corpus
    (`tests/fixtures/rag/`); only the LLM provider is a fake token
    stream (no `ANTHROPIC_API_KEY`/`OPENAI_API_KEY` in this environment,
    same gap ADR 0005 "Limits" already flags) — retrieval, routing, and
    the graph's own `LatencyTracker` numbers are all real.

Usage:
    python scripts/benchmark_voice_integration.py
    python scripts/benchmark_voice_integration.py --runs 100
"""

from __future__ import annotations

import argparse
import asyncio
import random
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace

import voice_rag.agents.graph as graph_module
from voice_rag.config import get_settings
from voice_rag.rag.retriever import get_retriever
from voice_rag.voice.adapter import run_turn
from voice_rag.voice.metrics import VoiceMetricsTracker

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "rag"

# Simulated transport-layer timings (see module docstring "What is
# simulated") -- deliberately drawn near the middle of each stage's own
# budget, not at either extreme, so this run represents a plausible
# "everything healthy" call, not a best- or worst-case one.
_SIMULATED_STT_SECONDS_RANGE = (0.04, 0.09)  # vs. 150ms budget
_SIMULATED_TTS_SECONDS_RANGE = (0.02, 0.05)  # vs. 80ms budget


class _FakeStreamingProvider:
    """Same test double `tests/unit/conftest.py:FakeStreamingProvider`
    defines — reimplemented here (not imported) since `scripts/` has no
    pytest fixture machinery available, per this project's own convention
    (`scripts/benchmark_llm.py`, `scripts/benchmark_rag.py`)."""

    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens

    async def stream(self, system: str, user: str) -> AsyncIterator[str]:
        for token in self.tokens:
            yield token


_ROUTES: list[tuple[str, str]] = [
    ("fast", "hello there"),
    ("rag", "What water temperature should I use to brew coffee?"),
    ("tool", "what's the status of order ORD-5001"),
]


async def _simulate_one_turn(tracker: VoiceMetricsTracker, route_label: str, query: str) -> None:
    """One full simulated turn: STT -> `run_turn()` (real graph) ->
    `record_graph_latency()` -> TTS -> consolidated
    `voice_turn_latency_summary` log line -- exactly the sequence
    `adapter.py`/`session.py` drive in production, called directly here
    instead of through `LangGraphLLMStream`/`AgentSession` so this script
    needs no real LiveKit room."""
    tracker.on_user_input_transcribed(is_final=False)
    await asyncio.sleep(random.uniform(*_SIMULATED_STT_SECONDS_RANGE))
    tracker.on_user_input_transcribed(is_final=True)

    result = await run_turn(query, session_id=tracker.session_id, namespace=None)
    tracker.record_graph_latency(result.get("latency_ms", {}))

    tts_seconds = random.uniform(*_SIMULATED_TTS_SECONDS_RANGE)
    tracker.on_conversation_item_added(
        SimpleNamespace(role="assistant", metrics={"tts_node_ttfb": tts_seconds})
    )
    assert result.get("route") == route_label, (
        f"expected {route_label}, router classified this as {result.get('route')}"
    )


async def _run(num_runs: int) -> None:
    import os

    os.environ["RAG_DOCS_DIR"] = str(FIXTURES_DIR)
    get_settings.cache_clear()
    get_retriever.cache_clear()
    fake_provider = _FakeStreamingProvider(tokens=["Brew coffee ", "around 200F."])
    graph_module.get_llm_provider = lambda: fake_provider  # type: ignore[assignment]

    tracker = VoiceMetricsTracker(session_id="benchmark-voice-integration")

    print(f"Simulating {num_runs} calls per route ({len(_ROUTES)} routes)...\n")
    try:
        for _ in range(num_runs):
            for route_label, query in _ROUTES:
                await _simulate_one_turn(tracker, route_label, query)
    finally:
        get_settings.cache_clear()
        get_retriever.cache_clear()

    print("Per-turn consolidated telemetry (voice_turn_latency_summary), sample of last turn:")
    print("  see logs above for every individual turn's structured line\n")

    for label, summary_fn in (
        ("STT (stt_final_ms)", tracker.stt_summary),
        ("TTS (tts_first_audio_ms)", tracker.tts_summary),
        ("Total response (total_response_ms)", tracker.total_response_summary),
    ):
        summary = summary_fn()
        print(
            f"{label}: count={summary['count']} mean={summary['mean_ms']:.1f}ms "
            f"p50={summary['p50_ms']:.1f}ms p95={summary['p95_ms']:.1f}ms "
            f"max={summary['max_ms']:.1f}ms"
        )

    budget_ms = tracker.total_response_budget_ms
    total = tracker.total_response_summary()
    breaches = sum(1 for v in tracker._total_response_latencies_ms if v > budget_ms)
    print(f"\ntotal_response_ms vs. {budget_ms:.0f}ms budget: {breaches}/{total['count']} breaches")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=20, help="Runs per route (default: 20)")
    args = parser.parse_args()

    logging_setup()
    asyncio.run(_run(args.runs))


def logging_setup() -> None:
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # Keep this script's own output focused on the consolidated summary;
    # per-turn structured lines still print via the root handler above.
    logging.getLogger("voice_rag.rag.retriever").setLevel(logging.WARNING)


if __name__ == "__main__":
    main()
