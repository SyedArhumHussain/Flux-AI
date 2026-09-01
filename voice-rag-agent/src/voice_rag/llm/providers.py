"""Streaming chat-completion providers for `llm/streaming.py`.

`StreamingLLMProvider` is a structural `Protocol` — the same pattern
`rag/retriever.py`'s `Retriever` and `rag/embeddings.py`'s
`EmbeddingProvider` already establish (see `AGENTS.md`: "`Protocol`s in
`rag/retriever.py` etc. are the pattern for provider-agnostic
interfaces") — so `generate_node` never hard-couples to one vendor. Two
implementations, selected by `Settings.llm_provider` (`"anthropic"` |
`"openai"`):

- `AnthropicStreamingProvider`: the official `anthropic` SDK
  (`AsyncAnthropic`), imported lazily — importing this module never
  requires the `anthropic` package unless this provider is actually
  built. Native token-by-token streaming via `client.messages.stream()`.
- `OpenAIStreamingProvider`: the official `openai` SDK (`AsyncOpenAI`),
  same lazy-import pattern, native streaming via
  `client.chat.completions.create(stream=True)`.

Both require the `llm` extra (`pip install -e ".[llm]"`) and a real API
key; only exercised for real in `tests/integration` when a key is
present — mirrors `rag/embeddings.py:OpenAIEmbeddingProvider` exactly.
See `docs/adr/0005-streaming-llm-generation.md`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from functools import lru_cache
from typing import Protocol

from voice_rag.config import Settings, get_settings


class StreamingLLMProvider(Protocol):
    """Contract every LLM backend satisfies: stream text deltas for one
    turn, given a system prompt and the caller's message.

    Must yield the first token as soon as the provider produces it —
    never buffer the full response before yielding anything (CLAUDE.md
    rule 1: "stream everything that can stream"). Implementations are
    async generators (`async def ... yield ...`), which satisfies this
    structurally: nothing runs, including the network call, until the
    caller actually asks for the first item.
    """

    async def stream(self, system: str, user: str) -> AsyncIterator[str]: ...


class AnthropicStreamingProvider:
    """Streams via the official `anthropic` SDK's async streaming helper.

    Thinking is explicitly disabled (`thinking={"type": "disabled"}`):
    Claude Sonnet 5 runs adaptive thinking by default when `thinking` is
    omitted, which inserts a reasoning phase *before* the first visible
    text token — directly at odds with the 150ms `llm_ttft` budget
    (`configs/latency_budgets.yaml`) for what is, by design, a short,
    grounded conversational reply rather than a task needing deep
    reasoning. Disabling thinking is explicitly supported on Sonnet 5
    (unlike Opus 5, where it has documented failure modes — this provider
    is not used with Opus-tier models without revisiting this). See
    `docs/adr/0005-streaming-llm-generation.md` for the full reasoning
    and the caveat that this wasn't empirically re-measured against a
    live API in the environment that ADR was written in.
    """

    def __init__(self, model: str, api_key: str | None, max_tokens: int):
        try:
            import anthropic  # noqa: F401
        except ImportError as exc:  # pragma: no cover - exercised only without anthropic
            raise ImportError(
                "AnthropicStreamingProvider requires the 'anthropic' package. "
                "Install it with: pip install -e '.[llm]'"
            ) from exc

        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self._client = None

    def _get_client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.AsyncAnthropic(api_key=self.api_key)
        return self._client

    async def stream(self, system: str, user: str) -> AsyncIterator[str]:
        client = self._get_client()
        async with client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            thinking={"type": "disabled"},
            messages=[{"role": "user", "content": user}],
        ) as stream:
            async for text in stream.text_stream:
                yield text


class OpenAIStreamingProvider:
    """Streams via the official `openai` SDK's async chat completions."""

    def __init__(self, model: str, api_key: str | None, max_tokens: int):
        try:
            import openai  # noqa: F401
        except ImportError as exc:  # pragma: no cover - exercised only without openai
            raise ImportError(
                "OpenAIStreamingProvider requires the 'openai' package. "
                "Install it with: pip install -e '.[llm]'"
            ) from exc

        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self._client = None

    def _get_client(self):
        if self._client is None:
            import openai

            self._client = openai.AsyncOpenAI(api_key=self.api_key)
        return self._client

    async def stream(self, system: str, user: str) -> AsyncIterator[str]:
        client = self._get_client()
        response = await client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            stream=True,
        )
        async for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


def build_llm_provider(settings: Settings) -> StreamingLLMProvider:
    """Construct the configured streaming provider from `settings`.

    Network calls happen only inside `.stream()`, not here — building
    this without a valid API key doesn't fail until it's actually used
    (same lazy pattern as `rag/embeddings.py:OpenAIEmbeddingProvider` and
    `rag/retriever.py:build_retriever`).
    """
    if settings.llm_provider == "openai":
        return OpenAIStreamingProvider(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            max_tokens=settings.llm_max_tokens,
        )
    return AnthropicStreamingProvider(
        model=settings.llm_model,
        api_key=settings.anthropic_api_key,
        max_tokens=settings.llm_max_tokens,
    )


@lru_cache
def get_llm_provider() -> StreamingLLMProvider:
    """Process-wide cached provider, built once from `get_settings()` —
    mirrors `get_settings()`/`rag/retriever.py:get_retriever()`'s own
    caching. Call `get_llm_provider.cache_clear()` (as tests do) to force
    a rebuild against changed settings."""
    return build_llm_provider(get_settings())
