import pytest

from voice_rag.llm.streaming import stream_response


def _chunk(text: str, source: str = "doc.md") -> dict:
    return {"text": text, "source": source, "score": 0.9}


@pytest.mark.asyncio
async def test_stream_response_yields_the_providers_tokens_in_order(fake_streaming_provider):
    fake = fake_streaming_provider(tokens=["one", "two", "three"])
    tokens = [t async for t in stream_response("q", [_chunk("fact")], provider=fake)]
    assert tokens == ["one", "two", "three"]


@pytest.mark.asyncio
async def test_stream_response_passes_the_query_through_as_the_user_message(
    fake_streaming_provider,
):
    fake = fake_streaming_provider(tokens=["ok"])
    async for _ in stream_response("What's the return policy?", [_chunk("fact")], provider=fake):
        pass
    assert fake.last_user == "What's the return policy?"


@pytest.mark.asyncio
async def test_stream_response_builds_a_grounded_system_prompt(fake_streaming_provider):
    fake = fake_streaming_provider(tokens=["ok"])
    chunks = [_chunk("The store closes at 9pm.", source="hours.md")]
    async for _ in stream_response("When do you close?", chunks, provider=fake):
        pass
    assert "The store closes at 9pm." in fake.last_system
    assert "NO EVIDENCE = NO FACTUAL CLAIM" in fake.last_system


@pytest.mark.asyncio
async def test_stream_response_is_lazy_until_first_token_is_requested(fake_streaming_provider):
    """Nothing in `stream_response` — including resolving the system
    prompt or calling the provider — should run before the caller asks
    for the first item. This is what lets `generate_node` measure TTFT
    by timing only the first `anext()` call."""
    fake = fake_streaming_provider(tokens=["ok"])
    gen = stream_response("q", [_chunk("fact")], provider=fake)
    assert fake.call_count == 0  # nothing has run yet
    await anext(gen)
    assert fake.call_count == 1


@pytest.mark.asyncio
async def test_stream_response_empty_context_still_yields_provider_tokens(fake_streaming_provider):
    """`stream_response` itself doesn't short-circuit on empty context —
    that decision belongs to `generate_node` (see its docstring); this
    function must still work correctly if called directly with none."""
    fake = fake_streaming_provider(tokens=["I don't know."])
    tokens = [t async for t in stream_response("q", [], provider=fake)]
    assert tokens == ["I don't know."]
    assert "nothing relevant" in fake.last_system.lower()


@pytest.mark.asyncio
async def test_stream_response_propagates_provider_errors(fake_streaming_provider):
    fake = fake_streaming_provider(tokens=["a", "b"], raise_after=1)
    with pytest.raises(RuntimeError):
        async for _ in stream_response("q", [_chunk("fact")], provider=fake):
            pass
