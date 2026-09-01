"""Streaming LLM generation, grounded in retrieved RAG context.

`stream_response()` is the single entry point `generate_node`
(`agents/graph.py`) calls: it builds the grounded, voice-appropriate
system prompt (`prompts.py`) and delegates token-by-token streaming to a
`StreamingLLMProvider` (`providers.py`). See
`docs/adr/0005-streaming-llm-generation.md` for the full design and the
grounding contract every implementation here satisfies: every claim in
the streamed response must be traceable to a chunk in `context`, and the
model must explicitly say when it doesn't know rather than guessing
(`CLAUDE.md`, "No fabricated information").
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from voice_rag.agents.state import RetrievedChunk
from voice_rag.llm.prompts import build_system_prompt
from voice_rag.llm.providers import StreamingLLMProvider, get_llm_provider


async def stream_response(
    query: str,
    context: list[RetrievedChunk],
    provider: StreamingLLMProvider | None = None,
) -> AsyncIterator[str]:
    """Stream response tokens grounded in `context`.

    `provider` is injectable for testing (a fake `StreamingLLMProvider`)
    without touching the process-wide `get_llm_provider()` cache;
    production call sites (`generate_node`) pass the real provider
    explicitly too — see `agents/graph.py`.

    An async generator: nothing in this function — including the
    provider's network call — runs until the caller asks for the first
    item, so measuring time-to-first-token around `anext()` of this
    generator's result (as `generate_node` does) measures real,
    end-to-end TTFT, not just the provider's.
    """
    resolved_provider = provider if provider is not None else get_llm_provider()
    system_prompt = build_system_prompt(context)
    async for token in resolved_provider.stream(system_prompt, query):
        yield token
