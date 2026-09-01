"""Integration coverage for Phase 7 (Multi-tier caching,
`docs/adr/0007-multi-tier-caching.md`): the real `CacheManager` — not
mocked — exercised through the compiled graph over a real ingested
corpus (`tests/fixtures/rag`), plus TTL expiration with a real clock and
a realistic multi-turn metrics summary.

No real external provider needed (LLM is still faked, per `AGENTS.md`:
`tests/unit` stays network-free — this file follows the same convention
even under `tests/integration`, since nothing here needs a real network
call), but this is deeper end-to-end coverage than `tests/unit/test_graph.py`'s
cache tests: real ingestion, real multi-turn sessions, real TTL wall-clock
expiration.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

import voice_rag.agents.graph as graph_module
from voice_rag.agents.graph import compile_graph
from voice_rag.cache.config import CacheConfig
from voice_rag.cache.manager import build_cache_manager, get_cache_manager
from voice_rag.config import get_settings
from voice_rag.rag.retriever import get_retriever

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "rag"


class _FakeProvider:
    """Minimal `StreamingLLMProvider` test double for this file — reused
    by every test below instead of `tests/unit/conftest.py`'s
    `fake_streaming_provider` fixture, since integration tests don't
    import unit fixtures (`AGENTS.md` structure: unit/integration stay
    independent test trees)."""

    def __init__(self, tokens: list[str]):
        self.tokens = tokens

    async def stream(self, system: str, user: str):
        for token in self.tokens:
            yield token


@pytest.fixture
def rag_graph(monkeypatch):
    """A compiled graph with real ingestion (`RAG_DOCS_DIR` -> the fixture
    corpus) and a faked LLM, isolated from every other test's cache/
    retriever/settings state."""
    monkeypatch.setenv("RAG_DOCS_DIR", str(FIXTURES_DIR))
    get_settings.cache_clear()
    get_retriever.cache_clear()
    get_cache_manager.cache_clear()
    monkeypatch.setattr(
        graph_module, "get_llm_provider", lambda: _FakeProvider(["Brew coffee ", "around 200°F."])
    )
    try:
        yield compile_graph()
    finally:
        get_settings.cache_clear()
        get_retriever.cache_clear()
        get_cache_manager.cache_clear()


COFFEE_QUERY = "What water temperature should I use to brew coffee?"
COFFEE_PARAPHRASE = "What temperature should the water be for brewing coffee?"


@pytest.mark.asyncio
async def test_exact_repeat_hits_l2_through_the_real_graph(rag_graph):
    first = await rag_graph.ainvoke({"session_id": "s1", "user_transcript": COFFEE_QUERY})
    assert first["cache_hit"] is False
    assert first["response_is_grounded"] is True

    second = await rag_graph.ainvoke({"session_id": "s1", "user_transcript": COFFEE_QUERY})
    assert second["cache_hit"] is True
    assert second["cache_tier"] == "l2"
    assert second["response_text"] == first["response_text"]
    assert second["retrieved_chunks"] == first["retrieved_chunks"]


@pytest.mark.asyncio
async def test_grounded_response_survives_a_session_change(rag_graph):
    """L2/L3 are namespace-scoped, not session-scoped — a different
    caller (different `session_id`, same namespace) asking the same
    question should still hit the cache. L1 (per-session history) is the
    only tier that's session-scoped."""
    await rag_graph.ainvoke({"session_id": "caller-1", "user_transcript": COFFEE_QUERY})
    second = await rag_graph.ainvoke({"session_id": "caller-2", "user_transcript": COFFEE_QUERY})
    assert second["cache_hit"] is True


@pytest.mark.asyncio
async def test_l1_session_history_is_recorded_across_the_two_turns_above(rag_graph):
    await rag_graph.ainvoke({"session_id": "s1", "user_transcript": COFFEE_QUERY})
    await rag_graph.ainvoke({"session_id": "s1", "user_transcript": COFFEE_QUERY})

    manager = get_cache_manager()
    history = manager.session.get_history(manager.config.default_namespace, "s1")
    assert len(history) == 2
    assert all(turn["query"] == COFFEE_QUERY for turn in history)


@pytest.mark.asyncio
async def test_ttl_expiration_is_real_not_simulated(monkeypatch):
    """Unlike the unit tests (which inject a fake `now`), this uses a
    real, very short TTL and a real `time.sleep` — proving expiration
    against an actual wall clock, not just the TTL arithmetic in
    isolation."""
    monkeypatch.setenv("RAG_DOCS_DIR", str(FIXTURES_DIR))
    monkeypatch.setenv("CACHE_RESPONSE_TTL_SECONDS", "0.05")
    monkeypatch.setenv("CACHE_SEMANTIC_TTL_SECONDS", "0.05")
    get_settings.cache_clear()
    get_retriever.cache_clear()
    get_cache_manager.cache_clear()
    monkeypatch.setattr(
        graph_module, "get_llm_provider", lambda: _FakeProvider(["Brew coffee ", "around 200°F."])
    )
    try:
        graph = compile_graph()
        first = await graph.ainvoke({"session_id": "s1", "user_transcript": COFFEE_QUERY})
        assert first["cache_hit"] is False

        immediate = await graph.ainvoke({"session_id": "s1", "user_transcript": COFFEE_QUERY})
        assert immediate["cache_hit"] is True  # still within the 0.05s TTL

        time.sleep(0.1)
        expired = await graph.ainvoke({"session_id": "s1", "user_transcript": COFFEE_QUERY})
        assert expired["cache_hit"] is False  # TTL has genuinely elapsed
    finally:
        get_settings.cache_clear()
        get_retriever.cache_clear()
        get_cache_manager.cache_clear()


@pytest.mark.asyncio
async def test_metrics_reflect_a_realistic_multi_turn_session(rag_graph):
    """A plausible small session: two exact repeats (L2), one paraphrase
    (L3, if it clears the empirically-tuned threshold), one genuinely
    novel question. Reports real numbers rather than asserting an exact
    hit rate, since L3's hit/miss on any single paraphrase pair depends
    on the (honestly imprecise, see ADR 0007 "Limits") hashing embedder
    — this test's job is proving the metrics *pipeline* is wired
    correctly end to end, not re-asserting the threshold sweep."""
    await rag_graph.ainvoke({"session_id": "s1", "user_transcript": COFFEE_QUERY})
    await rag_graph.ainvoke({"session_id": "s1", "user_transcript": COFFEE_QUERY})
    await rag_graph.ainvoke({"session_id": "s1", "user_transcript": COFFEE_PARAPHRASE})
    await rag_graph.ainvoke(
        {"session_id": "s1", "user_transcript": "Do you offer a warranty on the grinder?"}
    )

    metrics = get_cache_manager().metrics()
    assert metrics["l2_response"]["hits"] >= 1  # the exact repeat, at minimum
    assert metrics["l2_response"]["sets"] >= 1
    assert metrics["l1_session"]["sets"] >= 4  # one record_turn per turn above


@pytest.mark.asyncio
async def test_namespace_isolation_through_the_real_graph(rag_graph):
    tenant_a = await rag_graph.ainvoke(
        {"session_id": "s1", "user_transcript": COFFEE_QUERY, "namespace": "tenant-a"}
    )
    tenant_b_first = await rag_graph.ainvoke(
        {"session_id": "s1", "user_transcript": COFFEE_QUERY, "namespace": "tenant-b"}
    )
    tenant_a_repeat = await rag_graph.ainvoke(
        {"session_id": "s1", "user_transcript": COFFEE_QUERY, "namespace": "tenant-a"}
    )

    assert tenant_a["cache_hit"] is False  # each tenant's first turn is a genuine miss
    assert tenant_b_first["cache_hit"] is False
    assert tenant_a_repeat["cache_hit"] is True  # only the same tenant's repeat hits


def test_invalidate_namespace_clears_a_real_tenants_cache():
    """A direct `CacheManager` test (no graph) confirming invalidation
    works against real (not faked) L2/L3 storage — the operational path
    ops would use after re-ingesting one tenant's knowledge base."""
    manager = build_cache_manager(CacheConfig())
    manager.store_response(
        COFFEE_QUERY,
        response_text="Brew coffee around 200F.",
        response_is_grounded=True,
        retrieved_chunks=[],
        namespace="tenant-a",
    )
    assert manager.lookup_response(COFFEE_QUERY, namespace="tenant-a") is not None

    manager.invalidate_namespace("tenant-a")

    assert manager.lookup_response(COFFEE_QUERY, namespace="tenant-a") is None
