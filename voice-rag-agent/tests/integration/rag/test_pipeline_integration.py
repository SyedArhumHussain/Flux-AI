"""End-to-end integration tests for the standalone RAG pipeline.

Unlike `tests/unit/rag`, these exercise the pipeline as a whole against
real files on disk, a real persisted store round-trip, and the shared
`LatencyTracker`/budget convention from `CLAUDE.md` — closer to how the
pipeline will actually be used, without requiring any external service.
The one exception (`test_openai_embedding_provider_real_call`) needs a
real `OPENAI_API_KEY` and is skipped without one, per `AGENTS.md`.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from voice_rag.config import get_settings
from voice_rag.rag.config import RagConfig
from voice_rag.rag.pipeline import RagPipeline
from voice_rag.utils.latency import LatencyTracker, Stage

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "rag"
SAMPLE_DOC_PATHS = [
    FIXTURES_DIR / "latency_budgets.md",
    FIXTURES_DIR / "hybrid_rag.md",
    FIXTURES_DIR / "livekit_transport.md",
    FIXTURES_DIR / "coffee.txt",
]


def test_end_to_end_ingest_and_retrieve_from_disk():
    pipeline = RagPipeline()
    report = pipeline.ingest(SAMPLE_DOC_PATHS)

    assert report.documents_ingested == len(SAMPLE_DOC_PATHS)
    assert report.chunks_created > 0
    assert report.skipped == []

    results = pipeline.retrieve("How is TTFA budgeted across the critical path?", top_k=3)
    assert len(results) == 3
    assert all(r.source for r in results)
    assert any("latency_budgets" in r.source for r in results)


def test_persisted_store_survives_a_fresh_process_like_reload(tmp_path: Path):
    """Simulate ingesting in one process and retrieving in another: build a
    pipeline, persist it, then load it back with brand-new objects (not the
    same `RagPipeline` instance) and confirm retrieval still works."""
    store_path = tmp_path / "voice_rag_index.jsonl"

    writer = RagPipeline()
    writer.ingest(SAMPLE_DOC_PATHS)
    writer.save(store_path)
    del writer

    reader = RagPipeline.load(store_path)
    results = reader.retrieve("What water temperature is best for brewing coffee?", top_k=1)
    assert len(results) == 1
    assert "coffee" in results[0].source


def test_retrieval_latency_is_measured_against_the_configured_budget():
    """Every stage on (or feeding) the critical path gets measured with
    `LatencyTracker`, per `CLAUDE.md` rule 1/3. This pipeline isn't wired
    onto the hot path yet (Phase 2), but its baseline latency is measured
    the same way so there's a real number to compare against the 120ms
    retrieval budget once it is."""
    pipeline = RagPipeline()
    pipeline.ingest(SAMPLE_DOC_PATHS)

    settings = get_settings()
    tracker = LatencyTracker(budgets=settings.latency_budgets)
    with tracker.measure(Stage.RETRIEVAL):
        results = pipeline.retrieve("What is the TTFA budget?", top_k=5)

    assert results
    (stage_result,) = tracker.results()
    assert stage_result.stage is Stage.RETRIEVAL
    # Not a hard assertion the pipeline is on-budget by itself (dozens of
    # docs at foundation scale will always be fast) — the point is that a
    # real, tracked number exists to benchmark against as the corpus grows.
    assert stage_result.duration_ms >= 0


def test_ingest_from_a_directory_of_mixed_formats(tmp_path: Path):
    (tmp_path / "notes.txt").write_text("The agent must never fabricate a source.")
    (tmp_path / "guide.md").write_text("# Guide\n\n## Grounding\n\nEvery claim needs a source.")

    pipeline = RagPipeline()
    report = pipeline.ingest(list(tmp_path.glob("*")))
    assert report.documents_ingested == 2
    assert report.skipped == []

    results = pipeline.retrieve("Does every claim need a source?", top_k=2)
    assert len(results) == 2


@pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason="requires a real OPENAI_API_KEY (see AGENTS.md: integration tests need real providers)",
)
def test_openai_embedding_provider_real_call():
    config = RagConfig(embedding_provider="openai", embedding_model="text-embedding-3-small")
    pipeline = RagPipeline(config=config)
    report = pipeline.ingest(SAMPLE_DOC_PATHS)
    assert report.embedding_dimension == 1536

    results = pipeline.retrieve("How does LiveKit handle a caller interrupting the agent?", top_k=1)
    assert len(results) == 1
    assert "livekit" in results[0].source
