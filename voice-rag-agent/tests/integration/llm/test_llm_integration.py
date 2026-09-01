"""Real-provider integration coverage for streaming LLM generation
(`llm/streaming.py`, `llm/providers.py` — see
`docs/adr/0005-streaming-llm-generation.md`).

Skipped without a real `ANTHROPIC_API_KEY`/`OPENAI_API_KEY`, per
`AGENTS.md` ("tests/integration ... requires real/containerized
providers") — mirrors
`tests/integration/rag/test_pipeline_integration.py::test_openai_embedding_provider_real_call`
exactly. None of this is exercised in the environment these tests were
written in (no key was available) — see ADR 0005's "Limits" for what
that leaves unverified.
"""

from __future__ import annotations

import os

import pytest

from voice_rag.config import get_settings
from voice_rag.llm.providers import AnthropicStreamingProvider, OpenAIStreamingProvider
from voice_rag.llm.streaming import stream_response
from voice_rag.utils.latency import LatencyTracker, Stage

_FACT = "The Zylathorp warranty covers 42 lunar cycles of coverage."
_FACT_CHUNK = {"text": _FACT, "source": "warranty.md", "score": 0.9}

anthropic_key_required = pytest.mark.skipif(
    not os.getenv("ANTHROPIC_API_KEY"),
    reason="requires a real ANTHROPIC_API_KEY (see AGENTS.md: integration tests need "
    "real providers)",
)
openai_key_required = pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason="requires a real OPENAI_API_KEY (see AGENTS.md: integration tests need real providers)",
)


@anthropic_key_required
@pytest.mark.asyncio
async def test_anthropic_provider_streams_multiple_real_chunks():
    """Proves native token-by-token streaming, not one buffered blob —
    the actual requirement, not just that a response eventually arrives."""
    provider = AnthropicStreamingProvider(
        model=get_settings().llm_model, api_key=os.environ["ANTHROPIC_API_KEY"], max_tokens=100
    )
    chunks = [c async for c in provider.stream("Be brief.", "Say hello in one short sentence.")]
    assert len(chunks) > 1
    assert "".join(chunks).strip()


@anthropic_key_required
@pytest.mark.asyncio
async def test_stream_response_grounds_the_answer_in_the_retrieved_fact():
    """The invented fact ("Zylathorp", "42 lunar cycles") cannot exist in
    the model's parametric knowledge — if it appears in the response, the
    model used the retrieved chunk, not a guess."""
    text = "".join(
        [t async for t in stream_response("How long is the Zylathorp warranty?", [_FACT_CHUNK])]
    )
    assert "42" in text
    assert "zylathorp" in text.lower()


@anthropic_key_required
@pytest.mark.asyncio
async def test_stream_response_refuses_to_answer_from_unrelated_context():
    """CLAUDE.md rule 4, exercised against a real model: context about one
    topic must not be stretched into an answer about a different one."""
    unrelated_chunk = {
        "text": "Our store is open from 9am to 6pm on weekdays.",
        "source": "hours.md",
        "score": 0.9,
    }
    text = "".join(
        [t async for t in stream_response("What is the capital of France?", [unrelated_chunk])]
    ).lower()
    assert "paris" not in text


@anthropic_key_required
@pytest.mark.asyncio
async def test_stream_response_never_names_internal_rag_mechanics():
    text = "".join(
        [t async for t in stream_response("How long is the Zylathorp warranty?", [_FACT_CHUNK])]
    ).lower()
    for forbidden in ("vector database", "vector search", "retrieval", "knowledge base", "chunks"):
        assert forbidden not in text


@anthropic_key_required
@pytest.mark.asyncio
async def test_llm_ttft_is_measured_against_the_budget():
    """Real, measured baseline TTFT against a live Anthropic call — the
    number this whole ADR's latency section is missing without a key.
    Reports the number via the assertion message rather than hard-failing
    on a budget miss: a single real network call's latency is expected to
    vary, and this project's convention (see
    `tests/integration/rag/test_hybrid_integration.py`) is "assert a real,
    tracked number exists," not "assert it's always fast," for exactly
    that reason."""
    tracker = LatencyTracker(budgets=get_settings().latency_budgets)
    stream = stream_response("Say hello in one short sentence.", [_FACT_CHUNK])
    with tracker.measure(Stage.LLM_TTFT):
        await anext(stream)
    async for _ in stream:
        pass

    (result,) = tracker.results()
    assert result.duration_ms >= 0
    if not result.within_budget:
        pytest.fail(
            f"real Anthropic TTFT was {result.duration_ms:.1f}ms, over the "
            f"{result.budget_ms}ms budget — not a code bug, but worth recording "
            "if this becomes reproducible (see ADR 0005 Limits)."
        )


@openai_key_required
@pytest.mark.asyncio
async def test_openai_provider_streams_multiple_real_chunks():
    provider = OpenAIStreamingProvider(
        model="gpt-4o-mini", api_key=os.environ["OPENAI_API_KEY"], max_tokens=100
    )
    chunks = [c async for c in provider.stream("Be brief.", "Say hello in one short sentence.")]
    assert len(chunks) > 1
    assert "".join(chunks).strip()
