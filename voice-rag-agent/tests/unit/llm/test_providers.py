"""Unit tests for `llm/providers.py`.

`AnthropicStreamingProvider`/`OpenAIStreamingProvider` wrap the official
SDKs' async streaming clients — per `AGENTS.md` ("tests/unit stays
network-free"), the SDK's client classes are monkeypatched with fakes
that mimic the documented streaming shape (async-context-manager +
`.text_stream` for Anthropic, `stream=True` async iteration for OpenAI),
never a real network call. `tests/integration/llm/` covers the real
thing, gated on a real API key.
"""

from __future__ import annotations

import pytest

from voice_rag.config import Settings
from voice_rag.llm.providers import (
    AnthropicStreamingProvider,
    OpenAIStreamingProvider,
    build_llm_provider,
    get_llm_provider,
)


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


# -- build_llm_provider --


def test_build_llm_provider_defaults_to_anthropic():
    provider = build_llm_provider(_settings())
    assert isinstance(provider, AnthropicStreamingProvider)
    assert provider.model == "claude-sonnet-5"
    assert provider.max_tokens == 400


def test_build_llm_provider_selects_openai():
    provider = build_llm_provider(_settings(llm_provider="openai", llm_model="gpt-4o"))
    assert isinstance(provider, OpenAIStreamingProvider)
    assert provider.model == "gpt-4o"


def test_build_llm_provider_passes_through_api_key_and_max_tokens():
    provider = build_llm_provider(_settings(anthropic_api_key="sk-test-123", llm_max_tokens=100))
    assert provider.api_key == "sk-test-123"
    assert provider.max_tokens == 100


def test_get_llm_provider_is_cached():
    try:
        assert get_llm_provider() is get_llm_provider()
    finally:
        get_llm_provider.cache_clear()


# -- AnthropicStreamingProvider: lazy import, no network at construction --


def test_anthropic_provider_construction_does_not_require_a_network_call():
    # No API key set, no monkeypatched client -- must not raise or call out.
    provider = AnthropicStreamingProvider(model="claude-sonnet-5", api_key=None, max_tokens=400)
    assert provider._client is None


class _FakeAnthropicStreamCM:
    def __init__(self, tokens: list[str], captured_kwargs: list[dict]):
        self._tokens = tokens
        self._captured_kwargs = captured_kwargs

    def __call__(self, **kwargs):
        self._captured_kwargs.append(kwargs)
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    @property
    def text_stream(self):
        return self._agen()

    async def _agen(self):
        for token in self._tokens:
            yield token


class _FakeAnthropicMessages:
    def __init__(self, tokens: list[str]):
        self.captured_kwargs: list[dict] = []
        self._stream_cm = _FakeAnthropicStreamCM(tokens, self.captured_kwargs)

    def stream(self, **kwargs):
        return self._stream_cm(**kwargs)


class _FakeAsyncAnthropic:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key
        self.messages = _FakeAnthropicMessages(["Hel", "lo"])


@pytest.mark.asyncio
async def test_anthropic_provider_streams_text_deltas(monkeypatch):
    import anthropic

    monkeypatch.setattr(anthropic, "AsyncAnthropic", _FakeAsyncAnthropic)
    provider = AnthropicStreamingProvider(
        model="claude-sonnet-5", api_key="sk-fake", max_tokens=400
    )

    tokens = [t async for t in provider.stream("system prompt", "hello")]
    assert tokens == ["Hel", "lo"]


@pytest.mark.asyncio
async def test_anthropic_provider_disables_thinking_and_passes_system_and_model(monkeypatch):
    import anthropic

    monkeypatch.setattr(anthropic, "AsyncAnthropic", _FakeAsyncAnthropic)
    provider = AnthropicStreamingProvider(
        model="claude-sonnet-5", api_key="sk-fake", max_tokens=123
    )

    client = provider._get_client()
    async for _ in provider.stream("SYSTEM", "USER"):
        pass

    (kwargs,) = client.messages.captured_kwargs
    assert kwargs["model"] == "claude-sonnet-5"
    assert kwargs["max_tokens"] == 123
    assert kwargs["system"] == "SYSTEM"
    assert kwargs["messages"] == [{"role": "user", "content": "USER"}]
    assert kwargs["thinking"] == {"type": "disabled"}


@pytest.mark.asyncio
async def test_anthropic_provider_reuses_the_same_client_across_calls(monkeypatch):
    import anthropic

    monkeypatch.setattr(anthropic, "AsyncAnthropic", _FakeAsyncAnthropic)
    provider = AnthropicStreamingProvider(
        model="claude-sonnet-5", api_key="sk-fake", max_tokens=400
    )

    async for _ in provider.stream("s", "u"):
        pass
    first_client = provider._client
    async for _ in provider.stream("s", "u"):
        pass
    assert provider._client is first_client


# -- OpenAIStreamingProvider --


class _FakeDelta:
    def __init__(self, content: str | None):
        self.content = content


class _FakeChoice:
    def __init__(self, content: str | None):
        self.delta = _FakeDelta(content)


class _FakeChatChunk:
    def __init__(self, content: str | None):
        self.choices = [_FakeChoice(content)]


class _FakeChatCompletionStream:
    def __init__(self, tokens: list[str]):
        self._tokens = tokens

    def __aiter__(self):
        return self._agen()

    async def _agen(self):
        for token in self._tokens:
            yield _FakeChatChunk(token)


class _FakeAsyncOpenAI:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key
        self.captured_kwargs: list[dict] = []
        outer = self

        class _Completions:
            async def create(_self, **kwargs):
                outer.captured_kwargs.append(kwargs)
                return _FakeChatCompletionStream(["Hi ", "there"])

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


def test_openai_provider_construction_does_not_require_a_network_call():
    provider = OpenAIStreamingProvider(model="gpt-4o", api_key=None, max_tokens=400)
    assert provider._client is None


@pytest.mark.asyncio
async def test_openai_provider_streams_text_deltas(monkeypatch):
    import openai

    monkeypatch.setattr(openai, "AsyncOpenAI", _FakeAsyncOpenAI)
    provider = OpenAIStreamingProvider(model="gpt-4o", api_key="sk-fake", max_tokens=400)

    tokens = [t async for t in provider.stream("system prompt", "hello")]
    assert tokens == ["Hi ", "there"]


@pytest.mark.asyncio
async def test_openai_provider_passes_system_and_user_messages(monkeypatch):
    import openai

    monkeypatch.setattr(openai, "AsyncOpenAI", _FakeAsyncOpenAI)
    provider = OpenAIStreamingProvider(model="gpt-4o", api_key="sk-fake", max_tokens=123)

    client = provider._get_client()
    async for _ in provider.stream("SYSTEM", "USER"):
        pass

    (kwargs,) = client.captured_kwargs
    assert kwargs["model"] == "gpt-4o"
    assert kwargs["max_tokens"] == 123
    assert kwargs["stream"] is True
    assert kwargs["messages"] == [
        {"role": "system", "content": "SYSTEM"},
        {"role": "user", "content": "USER"},
    ]
