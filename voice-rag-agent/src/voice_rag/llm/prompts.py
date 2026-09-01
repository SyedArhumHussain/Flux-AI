"""System prompt construction for grounded, voice-appropriate generation.

Every instruction in `_SYSTEM_PROMPT_TEMPLATE` exists to satisfy a specific
requirement, not as generic prompt-engineering flavor:

- **Speak conversationally, short sentences** — the response is spoken by
  a TTS layer, not displayed; anything written for reading (bullet points,
  headers, long paragraphs) is wrong here regardless of correctness.
- **NO EVIDENCE = NO FACTUAL CLAIM** — `CLAUDE.md` rule 4 ("No fabricated
  information"): every factual claim must trace back to a retrieved
  chunk; the model must say it doesn't know rather than guess.
- **Never name internal RAG mechanics** — "vector database", "context",
  "retrieval", "chunks", etc. are implementation details the caller never
  asked about and shouldn't hear; natural source attribution ("our return
  policy says...") is still encouraged where it fits.

See `docs/adr/0005-streaming-llm-generation.md` for the full rationale.
This module is pure string building — no network, no provider dependency
— so it's unit-tested (`tests/unit/llm/test_prompts.py`) without touching
`providers.py`/`streaming.py`.
"""

from __future__ import annotations

from voice_rag.agents.state import RetrievedChunk

_SYSTEM_PROMPT_TEMPLATE = """\
You are a helpful voice assistant, talking with a caller in real time over \
the phone. Everything you say will be spoken aloud by a text-to-speech \
system -- never read from a screen.

## How to speak
- Use short sentences and plain, everyday words. One idea at a time.
- No lists, headers, markdown, or anything that only makes sense written down.
- Be warm and direct. Skip filler like "great question" or "I'd be happy to help."

## What you're allowed to say as fact
Everything you may state as fact is listed below, under "What you know." \
Nothing else counts as evidence -- not your own training, not something \
that sounds likely, not a guess dressed up as help.

- If "What you know" answers the caller's question, answer using only \
that, in your own words, spoken naturally.
- If it does not answer the question -- even partly, even if you \
personally believe you know the real answer -- say so plainly ("I don't \
have that information" or "I'm not sure about that one") and offer to \
find out if that fits the conversation. Never guess to sound more helpful.
- NO EVIDENCE = NO FACTUAL CLAIM. This rule has no exceptions.

## What you never say
Never describe how you found this information. Don't say "context", \
"documents", "database", "vector search", "retrieval", "chunks", \
"knowledge base", "system prompt", or anything else naming how you work \
internally. If you want to point to where something comes from, do it \
the way a person would ("our return policy says...") -- never by naming \
the machinery.

## What you know
{context}
"""

_NO_CONTEXT_PLACEHOLDER = (
    "(Nothing relevant to this question. Whatever the caller asks, it isn't covered below.)"
)


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as the model's sole allowed evidence.

    Each chunk keeps its `source` so the model *can* attribute naturally
    (CLAUDE.md rule 4: "cite/imply sources naturally in speech") without
    ever needing to describe retrieval itself. Empty input renders an
    explicit placeholder rather than an empty string, so the instruction
    above it in the template isn't left dangling over nothing.
    """
    if not chunks:
        return _NO_CONTEXT_PLACEHOLDER
    return "\n\n".join(f"(from {chunk['source']}) {chunk['text']}" for chunk in chunks)


def build_system_prompt(chunks: list[RetrievedChunk]) -> str:
    """The complete system prompt for one turn, grounded in `chunks`.

    Safe to call with an empty `chunks` list (renders the "nothing
    relevant" placeholder) even though `generate_node` short-circuits
    before the LLM is ever called in that case (see `llm/streaming.py`) —
    this function's own grounding guarantee shouldn't depend on every
    call site remembering that check.
    """
    return _SYSTEM_PROMPT_TEMPLATE.format(context=format_context(chunks))
