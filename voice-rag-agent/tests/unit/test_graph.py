import asyncio
import time
from pathlib import Path

import pytest

import voice_rag.agents.graph as graph_module
from voice_rag.agents.graph import compile_graph, generate_node
from voice_rag.cache.manager import get_cache_manager
from voice_rag.config import get_settings
from voice_rag.rag.retriever import get_retriever
from voice_rag.tools.registry import ToolRegistry

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "rag"


@pytest.mark.asyncio
async def test_graph_compiles_and_returns_no_chunks_when_retrieval_unconfigured():
    """`retrieve_node` calls the real retriever (see
    `test_graph_retrieves_real_chunks_when_a_docs_dir_is_configured`
    below) — this test covers the other, equally real path: no
    `RAG_INDEX_PATH`/`RAG_DOCS_DIR` set (the default test environment),
    so the underlying `RagPipeline` is empty and genuinely has nothing to
    return. Not a stub anymore, just an honestly empty result.

    Uses a genuine question (not "hello" — the Fast Router, ADR 0006,
    would route that FAST and never reach `retrieve_node` at all; see the
    router-dispatch tests below for that path) so this test still
    exercises the RAG route's degrade-gracefully behavior specifically.
    """
    graph = compile_graph()
    result = await graph.ainvoke(
        {"session_id": "test", "user_transcript": "What is your return policy?"}
    )
    assert result["route"] == "rag"
    assert result["retrieved_chunks"] == []
    # Ungrounded because retrieval genuinely found nothing — this is the
    # expected behavior when unconfigured, not a real answer.
    assert result["response_is_grounded"] is False
    assert result["latency_ms"]["retrieval"] >= 0


@pytest.mark.asyncio
async def test_graph_retrieves_real_chunks_when_a_docs_dir_is_configured(
    monkeypatch, fake_streaming_provider
):
    """Proves the wiring itself, not just the graceful-degradation path
    above: with `RAG_DOCS_DIR` pointing at real documents, `retrieve_node`
    returns real, source-attributed, reranked chunks
    (`rag/retriever.py:RagRetriever` -> `RagPipeline.aretrieve_reranked()`
    — see ADR 0002/0003) and `generate_node` streams a grounded response
    from them (`llm/streaming.py` — ADR 0005). The LLM provider is faked
    (`AGENTS.md`: `tests/unit` stays network-free) — `generate_node`'s own
    real-generation behavior is covered in detail below; this test is
    about the two real nodes composing correctly end to end."""
    monkeypatch.setenv("RAG_DOCS_DIR", str(FIXTURES_DIR))
    get_settings.cache_clear()
    get_retriever.cache_clear()
    get_cache_manager.cache_clear()  # fresh, empty cache -- this test wants a real miss
    fake = fake_streaming_provider(tokens=["Brew coffee ", "around 200°F."])
    monkeypatch.setattr(graph_module, "get_llm_provider", lambda: fake)
    try:
        graph = compile_graph()
        result = await graph.ainvoke(
            {
                "session_id": "test",
                "user_transcript": "What water temperature should I use to brew coffee?",
            }
        )
        assert result["retrieved_chunks"]
        assert all(c["source"] and c["text"] for c in result["retrieved_chunks"])
        assert any("coffee" in c["source"] for c in result["retrieved_chunks"])
        assert result["response_text"] == "Brew coffee around 200°F."
        assert result["response_is_grounded"] is True
        assert result["cache_hit"] is False
        assert result["latency_ms"]["cache_lookup"] >= 0
        assert result["latency_ms"]["retrieval"] >= 0
        assert result["latency_ms"]["llm_ttft"] >= 0
    finally:
        get_settings.cache_clear()
        get_retriever.cache_clear()
        get_cache_manager.cache_clear()


# -- router dispatch: FAST/TOOL/FALLBACK never touch retrieve/generate --


def _forbid_retriever(monkeypatch):
    def _must_not_be_called():
        raise AssertionError("get_retriever() should not be called off the RAG route")

    monkeypatch.setattr(graph_module, "get_retriever", _must_not_be_called)


def _forbid_llm_provider(monkeypatch):
    def _must_not_be_called():
        raise AssertionError("get_llm_provider() should not be called off the RAG route")

    monkeypatch.setattr(graph_module, "get_llm_provider", _must_not_be_called)


@pytest.mark.asyncio
async def test_graph_fast_route_never_touches_retrieval_or_generation(monkeypatch):
    """The Fast Router's whole point (ADR 0006): FAST-routed turns must
    never execute retrieve_node/generate_node at all, not just skip their
    effects — proven by making both underlying provider factories raise
    if they're ever reached."""
    _forbid_retriever(monkeypatch)
    _forbid_llm_provider(monkeypatch)

    graph = compile_graph()
    result = await graph.ainvoke({"session_id": "test", "user_transcript": "hello there"})

    assert result["route"] == "fast"
    assert result["response_text"]
    assert "retrieved_chunks" not in result
    assert result["response_is_grounded"] is False
    assert result["latency_ms"]["router"] >= 0
    assert "retrieval" not in result["latency_ms"]
    assert "llm_ttft" not in result["latency_ms"]


@pytest.mark.asyncio
async def test_graph_tool_route_returns_a_stub_response_for_unmatched_tool_intents(monkeypatch):
    """`Route.TOOL` intents beyond the two shipped mock tools
    (`cancel`/`book_schedule`/`update_account` — `agents/router.py`)
    still get the original graceful deflection (ADR 0006), unchanged by
    ADR 0008's real `customer_lookup`/`order_status` tools."""
    _forbid_retriever(monkeypatch)
    _forbid_llm_provider(monkeypatch)

    graph = compile_graph()
    result = await graph.ainvoke(
        {"session_id": "test", "user_transcript": "cancel my subscription please"}
    )

    assert result["route"] == "tool"
    assert result["response_text"] == graph_module._TOOL_NOT_YET_SUPPORTED_RESPONSE
    assert result["response_is_grounded"] is False
    assert result["tool_name"] is None
    assert result["tool_success"] is False


# -- tool: real mock-tool execution (docs/adr/0008-tool-architecture.md) --


@pytest.mark.asyncio
async def test_graph_tool_route_executes_order_status_and_never_touches_rag(monkeypatch):
    """TOOL-routed turns must never execute retrieve/generate — same
    proof pattern as the FAST/FALLBACK tests above, now exercised
    against a real (mock) tool execution rather than a stub."""
    _forbid_retriever(monkeypatch)
    _forbid_llm_provider(monkeypatch)

    graph = compile_graph()
    result = await graph.ainvoke(
        {"session_id": "test", "user_transcript": "what's the status of order ORD-5001"}
    )

    assert result["route"] == "tool"
    assert result["tool_name"] == "order_status"
    assert result["tool_success"] is True
    assert result["response_is_grounded"] is True
    assert "shipped" in result["response_text"]
    assert "retrieved_chunks" not in result
    assert result["latency_ms"]["tool_execution"] >= 0
    assert "retrieval" not in result["latency_ms"]
    assert "llm_ttft" not in result["latency_ms"]


@pytest.mark.asyncio
async def test_graph_tool_route_executes_customer_lookup(monkeypatch):
    _forbid_retriever(monkeypatch)
    _forbid_llm_provider(monkeypatch)

    graph = compile_graph()
    result = await graph.ainvoke(
        {
            "session_id": "test",
            "user_transcript": "can you pull up customer account CUST-1001 information",
        }
    )

    assert result["tool_name"] == "customer_lookup"
    assert result["tool_success"] is True
    assert "Jordan Rivera" in result["response_text"]


@pytest.mark.asyncio
async def test_graph_tool_route_not_found_is_still_grounded(monkeypatch):
    """A definitive "no such order" is a real, backend-verified answer —
    not the same as "nothing was checked" (ADR 0008)."""
    _forbid_retriever(monkeypatch)
    _forbid_llm_provider(monkeypatch)

    graph = compile_graph()
    result = await graph.ainvoke(
        {"session_id": "test", "user_transcript": "what's the status of order ORD-9999"}
    )

    assert result["tool_name"] == "order_status"
    assert result["tool_success"] is True
    assert result["response_is_grounded"] is True
    assert "couldn't find" in result["response_text"].lower()


@pytest.mark.asyncio
async def test_graph_tool_route_degrades_gracefully_when_no_id_extracted(monkeypatch):
    _forbid_retriever(monkeypatch)
    _forbid_llm_provider(monkeypatch)

    graph = compile_graph()
    result = await graph.ainvoke(
        {"session_id": "test", "user_transcript": "what's the status of my order"}
    )

    assert result["tool_name"] == "order_status"
    assert result["tool_success"] is False
    assert result["response_is_grounded"] is False
    assert result["response_text"] == graph_module._TOOL_INPUT_NOT_UNDERSTOOD_RESPONSE


@pytest.mark.asyncio
async def test_graph_tool_route_degrades_gracefully_on_execution_failure(monkeypatch):
    """A tool that can't be reached (timeout/transient failure exhausted)
    must produce the graceful fallback, never crash the graph — the
    task's explicit ask."""

    class _AlwaysFailingOrderStatusTool:
        name = "order_status"
        input_model = graph_module.get_tool_registry().get("order_status").input_model
        trigger_keywords = graph_module.get_tool_registry().get("order_status").trigger_keywords

        def extract_arguments(self, query):
            return {"order_id": "ORD-5001"}

        async def run(self, tool_input):
            raise RuntimeError("simulated permanent backend failure")

        def render(self, result):
            return "unreachable"

    broken_registry = ToolRegistry()
    broken_registry.register(_AlwaysFailingOrderStatusTool())
    monkeypatch.setattr(graph_module, "get_tool_registry", lambda: broken_registry)

    graph = compile_graph()
    result = await graph.ainvoke(
        {"session_id": "test", "user_transcript": "what's the status of order ORD-5001"}
    )

    assert result["tool_name"] == "order_status"
    assert result["tool_success"] is False
    assert result["response_is_grounded"] is False
    assert result["response_text"] == graph_module._TOOL_EXECUTION_FAILED_RESPONSE


@pytest.mark.asyncio
async def test_graph_tool_route_enforces_a_hard_timeout(monkeypatch):
    """A tool that never responds must not hang the turn — proves the
    strict-timeout requirement end to end through the compiled graph,
    not just at the `execute_tool()` unit level."""

    class _HangingOrderStatusTool:
        name = "order_status"
        input_model = graph_module.get_tool_registry().get("order_status").input_model
        trigger_keywords = graph_module.get_tool_registry().get("order_status").trigger_keywords

        def extract_arguments(self, query):
            return {"order_id": "ORD-5001"}

        async def run(self, tool_input):
            await asyncio.sleep(10.0)
            raise AssertionError("should have been cancelled by the timeout")

        def render(self, result):
            return "unreachable"

    hanging_registry = ToolRegistry()
    hanging_registry.register(_HangingOrderStatusTool())
    monkeypatch.setattr(graph_module, "get_tool_registry", lambda: hanging_registry)

    graph = compile_graph()
    start = time.monotonic()
    result = await graph.ainvoke(
        {"session_id": "test", "user_transcript": "what's the status of order ORD-5001"}
    )
    elapsed = time.monotonic() - start

    assert result["tool_success"] is False
    assert result["response_text"] == graph_module._TOOL_EXECUTION_FAILED_RESPONSE
    assert elapsed < 1.0  # nowhere near the tool's 10s simulated hang


@pytest.mark.asyncio
async def test_graph_tool_route_reuses_l1_cache_on_a_repeated_call(monkeypatch):
    """Closes the gap ADR 0007 flagged: a second identical tool call in
    the same session skips execution entirely (tool_execution latency
    0.0), served from `cache/session_cache.py`'s tool-output tier."""
    _forbid_retriever(monkeypatch)
    _forbid_llm_provider(monkeypatch)

    graph = compile_graph()
    query = "what's the status of order ORD-5001"

    first = await graph.ainvoke({"session_id": "s1", "user_transcript": query})
    assert first["tool_success"] is True
    assert first["latency_ms"]["tool_execution"] > 0

    second = await graph.ainvoke({"session_id": "s1", "user_transcript": query})
    assert second["tool_success"] is True
    assert second["response_text"] == first["response_text"]
    assert second["latency_ms"]["tool_execution"] == 0.0


@pytest.mark.asyncio
async def test_graph_fallback_route_deflects_without_crashing(monkeypatch):
    _forbid_retriever(monkeypatch)
    _forbid_llm_provider(monkeypatch)

    graph = compile_graph()
    result = await graph.ainvoke(
        {"session_id": "test", "user_transcript": "what's the weather like today"}
    )

    assert result["route"] == "fallback"
    assert result["response_text"] == graph_module._FALLBACK_RESPONSE
    assert result["response_is_grounded"] is False


@pytest.mark.asyncio
async def test_graph_router_populates_diagnostic_fields():
    graph = compile_graph()
    result = await graph.ainvoke({"session_id": "test", "user_transcript": "hi"})
    assert result["route"] == "fast"
    assert result["route_method"] == "heuristic"
    assert result["route_confidence"] > 0.9
    assert result["route_pattern"] == "greeting"


# -- cache: pre-retrieval short-circuit (docs/adr/0007-multi-tier-caching.md) --


@pytest.mark.asyncio
async def test_graph_cache_hit_short_circuits_retrieve_and_generate(monkeypatch):
    """A pre-seeded cache hit must skip `retrieve`/`generate` entirely —
    proven, not just asserted, the same "make the provider factory raise
    if it's ever reached" pattern ADR 0006 established for FAST/TOOL/
    FALLBACK (`_forbid_retriever`/`_forbid_llm_provider` above)."""
    _forbid_retriever(monkeypatch)
    _forbid_llm_provider(monkeypatch)

    manager = get_cache_manager()
    manager.store_response(
        "What is your return policy?",
        response_text="We accept returns within 30 days.",
        response_is_grounded=True,
        retrieved_chunks=[{"text": "30-day returns.", "source": "policy.md", "score": 0.9}],
    )

    graph = compile_graph()
    result = await graph.ainvoke(
        {"session_id": "test", "user_transcript": "What is your return policy?"}
    )

    assert result["route"] == "rag"
    assert result["cache_hit"] is True
    assert result["cache_tier"] == "l2"
    assert result["response_text"] == "We accept returns within 30 days."
    assert result["response_is_grounded"] is True
    assert result["retrieved_chunks"] == [
        {"text": "30-day returns.", "source": "policy.md", "score": 0.9}
    ]
    assert result["latency_ms"]["cache_lookup"] >= 0
    assert "retrieval" not in result["latency_ms"]
    assert "llm_ttft" not in result["latency_ms"]


@pytest.mark.asyncio
async def test_graph_cache_miss_then_populates_cache_for_next_turn(
    monkeypatch, fake_streaming_provider
):
    """Full round trip through the real cache manager (not mocked): a
    miss runs `retrieve`/`generate` normally and `cache_store_node`
    writes the grounded result back; a second, identical turn then hits
    the cache and — per the test above — must skip retrieve/generate."""
    monkeypatch.setenv("RAG_DOCS_DIR", str(FIXTURES_DIR))
    get_settings.cache_clear()
    get_retriever.cache_clear()
    fake = fake_streaming_provider(tokens=["Brew coffee ", "around 200°F."])
    monkeypatch.setattr(graph_module, "get_llm_provider", lambda: fake)
    try:
        graph = compile_graph()
        query = "What water temperature should I use to brew coffee?"

        first = await graph.ainvoke({"session_id": "s1", "user_transcript": query})
        assert first["cache_hit"] is False
        assert first["response_is_grounded"] is True

        _forbid_retriever(monkeypatch)
        _forbid_llm_provider(monkeypatch)
        second = await graph.ainvoke({"session_id": "s1", "user_transcript": query})

        assert second["cache_hit"] is True
        assert second["cache_tier"] == "l2"
        assert second["response_text"] == first["response_text"]
    finally:
        get_settings.cache_clear()
        get_retriever.cache_clear()


@pytest.mark.asyncio
async def test_graph_ungrounded_response_is_never_cached():
    """`cache_store_node` must not write `_NO_EVIDENCE_RESPONSE` into the
    cache — a repeat of the same unanswerable query must miss again, not
    confidently replay the refusal from cache forever (see
    `docs/adr/0007-multi-tier-caching.md`: caching a refusal risks
    serving a stale negative after the knowledge base is updated)."""
    graph = compile_graph()
    query = "What is your return policy?"

    first = await graph.ainvoke({"session_id": "test", "user_transcript": query})
    assert first["response_is_grounded"] is False

    second = await graph.ainvoke({"session_id": "test", "user_transcript": query})
    assert second["cache_hit"] is False


@pytest.mark.asyncio
async def test_graph_cache_respects_namespace_isolation():
    """Two different `namespace` values must not share cache entries —
    the multi-tenant isolation requirement (docs/adr/0007). Retrieval is
    left unconfigured on purpose (no `RAG_DOCS_DIR`/`RAG_INDEX_PATH`), so
    a real miss degrades to the deterministic no-evidence response
    (ADR 0004/0005) — distinguishable from tenant-a's cached text without
    needing to forbid/catch anything."""
    manager = get_cache_manager()
    manager.store_response(
        "What is your return policy?",
        response_text="Tenant A's 30-day policy.",
        response_is_grounded=True,
        retrieved_chunks=[],
        namespace="tenant-a",
    )

    graph = compile_graph()
    result = await graph.ainvoke(
        {
            "session_id": "test",
            "user_transcript": "What is your return policy?",
            "namespace": "tenant-b",
        }
    )

    assert result["cache_hit"] is False
    assert result["response_text"] != "Tenant A's 30-day policy."

    tenant_a_result = await graph.ainvoke(
        {
            "session_id": "test",
            "user_transcript": "What is your return policy?",
            "namespace": "tenant-a",
        }
    )
    assert tenant_a_result["cache_hit"] is True
    assert tenant_a_result["response_text"] == "Tenant A's 30-day policy."


@pytest.mark.asyncio
async def test_graph_fast_route_never_touches_cache(monkeypatch):
    """FAST-routed turns don't pass through `cache_lookup`/`cache_store`
    at all (`build_graph()`'s conditional edges) — `cache_hit`/
    `cache_tier` are simply absent from state, not `False`/`None`."""
    _forbid_retriever(monkeypatch)
    _forbid_llm_provider(monkeypatch)

    graph = compile_graph()
    result = await graph.ainvoke({"session_id": "test", "user_transcript": "hello there"})

    assert "cache_hit" not in result
    assert "cache_tier" not in result


# -- generate_node --


@pytest.mark.asyncio
async def test_generate_node_skips_the_llm_entirely_when_no_chunks(monkeypatch):
    """Grounding for the "nothing retrieved" case is deterministic, not
    model-dependent — see `generate_node`'s docstring. Proven here by
    making `get_llm_provider` raise if it's ever called."""

    def _must_not_be_called():
        raise AssertionError("get_llm_provider() should not be called with no chunks")

    monkeypatch.setattr(graph_module, "get_llm_provider", _must_not_be_called)

    result = await generate_node({"user_transcript": "anything", "retrieved_chunks": []})
    assert result["response_text"] == graph_module._NO_EVIDENCE_RESPONSE
    assert result["response_is_grounded"] is False
    assert result["latency_ms"]["llm_ttft"] == 0.0


@pytest.mark.asyncio
async def test_generate_node_streams_a_grounded_response(monkeypatch, fake_streaming_provider):
    fake = fake_streaming_provider(tokens=["The ", "water ", "should ", "be ", "hot."])
    monkeypatch.setattr(graph_module, "get_llm_provider", lambda: fake)

    chunks = [{"text": "Use water just off the boil.", "source": "coffee.txt", "score": 0.9}]
    result = await generate_node(
        {"user_transcript": "What temperature?", "retrieved_chunks": chunks}
    )

    assert result["response_text"] == "The water should be hot."
    assert result["response_is_grounded"] is True
    assert result["latency_ms"]["llm_ttft"] >= 0
    assert fake.call_count == 1
    assert fake.last_user == "What temperature?"


@pytest.mark.asyncio
async def test_generate_node_system_prompt_carries_the_guardrails(
    monkeypatch, fake_streaming_provider
):
    """The system prompt, not the (unverifiable-without-a-real-model)
    generated text, is what a unit test can actually assert on — see
    `tests/unit/llm/test_prompts.py` for the exhaustive version of this
    check; this is a smoke test that `generate_node` actually uses it."""
    fake = fake_streaming_provider(tokens=["ok"])
    monkeypatch.setattr(graph_module, "get_llm_provider", lambda: fake)

    chunks = [{"text": "Some fact.", "source": "doc.md", "score": 0.9}]
    await generate_node({"user_transcript": "q", "retrieved_chunks": chunks})

    assert "NO EVIDENCE = NO FACTUAL CLAIM" in fake.last_system
    assert "vector search" in fake.last_system.lower() or "database" in fake.last_system.lower()


@pytest.mark.asyncio
async def test_generate_node_falls_back_when_the_provider_yields_nothing(
    monkeypatch, fake_streaming_provider
):
    fake = fake_streaming_provider(tokens=[])
    monkeypatch.setattr(graph_module, "get_llm_provider", lambda: fake)

    chunks = [{"text": "Some fact.", "source": "doc.md", "score": 0.9}]
    result = await generate_node({"user_transcript": "q", "retrieved_chunks": chunks})

    assert result["response_text"] == graph_module._NO_EVIDENCE_RESPONSE
    assert result["response_is_grounded"] is False


@pytest.mark.asyncio
async def test_generate_node_degrades_on_immediate_generation_failure(
    monkeypatch, fake_streaming_provider
):
    fake = fake_streaming_provider(tokens=["never yielded"], raise_after=0)
    monkeypatch.setattr(graph_module, "get_llm_provider", lambda: fake)

    chunks = [{"text": "Some fact.", "source": "doc.md", "score": 0.9}]
    result = await generate_node({"user_transcript": "q", "retrieved_chunks": chunks})

    assert result["response_text"] == graph_module._GENERATION_FAILED_RESPONSE
    assert result["response_is_grounded"] is False


@pytest.mark.asyncio
async def test_generate_node_degrades_on_mid_stream_generation_failure(
    monkeypatch, fake_streaming_provider
):
    """Same failure mode, but after the first token already streamed
    successfully (and TTFT was already measured) — the accumulated
    partial text is still discarded in favor of the fixed fallback (see
    `generate_node`'s docstring: nothing has actually been spoken yet in
    this graph, since TTS hand-off doesn't exist yet)."""
    fake = fake_streaming_provider(tokens=["partial", "more"], raise_after=1)
    monkeypatch.setattr(graph_module, "get_llm_provider", lambda: fake)

    chunks = [{"text": "Some fact.", "source": "doc.md", "score": 0.9}]
    result = await generate_node({"user_transcript": "q", "retrieved_chunks": chunks})

    assert result["response_text"] == graph_module._GENERATION_FAILED_RESPONSE
    assert result["response_is_grounded"] is False
