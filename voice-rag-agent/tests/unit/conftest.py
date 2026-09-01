"""Shared fixtures for `tests/unit`.

`FakeStreamingProvider` is the mocked provider boundary `AGENTS.md`
requires ("`tests/unit` must stay dependency-free... Mock provider
boundaries") for LLM generation — used by `tests/unit/llm/` and
`test_graph.py`'s `generate_node` tests, the same way `rag/`'s tests
never make a real network call either.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable

import pytest

from voice_rag.cache.manager import get_cache_manager
from voice_rag.tools.registry import get_tool_registry


@pytest.fixture(autouse=True)
def _isolated_cache_manager():
    """`get_cache_manager()` is a process-wide `@lru_cache` singleton
    (mirrors `get_retriever()`/`get_llm_provider()`) — every RAG-route
    graph invocation now touches it via `cache_lookup_node`/
    `cache_store_node`. Without this, an entry written by one test could
    leak into another via that shared cache, since pytest runs the whole
    suite in one process. Autouse so no individual test has to remember
    to clear it — the same reasoning `get_settings`/`get_retriever` are
    explicitly cleared for in `tests/unit/test_graph.py`, just applied
    once here instead of at every call site."""
    get_cache_manager.cache_clear()
    yield
    get_cache_manager.cache_clear()


@pytest.fixture(autouse=True)
def _isolated_tool_registry():
    """Same reasoning as `_isolated_cache_manager` above, for
    `get_tool_registry()` (`tools/registry.py`, ADR 0008) — tests that
    monkeypatch `graph_module.get_tool_registry` don't need this (the
    `monkeypatch` fixture reverts that on its own), but a stray direct
    call to the real cached singleton from any other test should always
    see a freshly built registry, not one left over from a previous
    test's env-var overrides."""
    get_tool_registry.cache_clear()
    yield
    get_tool_registry.cache_clear()


class FakeStreamingProvider:
    """A `StreamingLLMProvider` (`llm/providers.py`) test double: yields a
    fixed token sequence, optionally raising partway through instead of
    finishing it. Records the last `(system, user)` call so tests can
    assert on what `stream_response`/`generate_node` actually sent —
    e.g. that the system prompt carries the grounding guardrails.
    """

    def __init__(self, tokens: list[str], raise_after: int | None = None):
        self.tokens = tokens
        self.raise_after = raise_after
        self.last_system: str | None = None
        self.last_user: str | None = None
        self.call_count = 0

    async def stream(self, system: str, user: str) -> AsyncIterator[str]:
        self.call_count += 1
        self.last_system = system
        self.last_user = user
        for i, token in enumerate(self.tokens):
            if self.raise_after is not None and i == self.raise_after:
                raise RuntimeError("simulated provider failure")
            yield token


@pytest.fixture
def fake_streaming_provider() -> Callable[..., FakeStreamingProvider]:
    """Factory fixture — `fake_streaming_provider(tokens=[...])`, optionally
    `raise_after=N` to simulate a mid-stream failure. The fixture value
    *is* the class (callable as its own constructor); a plain function
    factory would just forward `**kwargs` to it for no added benefit.
    """
    return FakeStreamingProvider
