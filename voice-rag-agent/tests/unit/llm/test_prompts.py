from voice_rag.llm.prompts import build_system_prompt, format_context


def _chunk(text: str, source: str = "doc.md", score: float = 0.9) -> dict:
    return {"text": text, "source": source, "score": score}


# -- format_context --


def test_format_context_includes_text_and_source():
    ctx = format_context([_chunk("Water should be near boiling.", source="coffee.txt")])
    assert "Water should be near boiling." in ctx
    assert "coffee.txt" in ctx


def test_format_context_joins_multiple_chunks():
    ctx = format_context(
        [_chunk("First fact.", source="a.md"), _chunk("Second fact.", source="b.md")]
    )
    assert "First fact." in ctx
    assert "Second fact." in ctx
    assert "a.md" in ctx
    assert "b.md" in ctx


def test_format_context_empty_list_is_an_explicit_placeholder_not_blank():
    ctx = format_context([])
    assert ctx.strip() != ""
    assert "nothing" in ctx.lower() or "not" in ctx.lower()


# -- build_system_prompt: the guardrails from the task requirements --


def test_system_prompt_instructs_conversational_short_sentences():
    prompt = build_system_prompt([_chunk("fact")])
    lower = prompt.lower()
    assert "short sentences" in lower
    assert "spoken" in lower or "speak" in lower


def test_system_prompt_enforces_no_evidence_no_factual_claim():
    prompt = build_system_prompt([_chunk("fact")])
    assert "NO EVIDENCE = NO FACTUAL CLAIM" in prompt


def test_system_prompt_instructs_saying_i_dont_know_when_insufficient():
    prompt = build_system_prompt([_chunk("fact")])
    lower = prompt.lower()
    assert "don't have that information" in lower or "not sure" in lower
    assert "never guess" in lower


def test_system_prompt_forbids_naming_internal_rag_mechanics():
    prompt = build_system_prompt([_chunk("fact")])
    lower = prompt.lower()
    # The instruction *names* these terms (to forbid them) — assert the
    # forbidding instruction exists, not that the words are absent.
    assert "vector search" in lower or "database" in lower
    assert "retrieval" in lower
    assert "never" in lower or "don't say" in lower


def test_system_prompt_embeds_the_chunk_text_as_the_only_evidence():
    prompt = build_system_prompt([_chunk("The espresso machine needs 9 bars of pressure.")])
    assert "9 bars of pressure" in prompt


def test_system_prompt_with_no_chunks_still_instructs_refusal():
    """`build_system_prompt([])` must be safe and still grounded, even
    though `generate_node` short-circuits before ever calling this with
    an empty list in practice — the function's own guarantee shouldn't
    depend on that caller behavior (see its docstring)."""
    prompt = build_system_prompt([])
    assert "NO EVIDENCE = NO FACTUAL CLAIM" in prompt
    assert "nothing relevant" in prompt.lower()
