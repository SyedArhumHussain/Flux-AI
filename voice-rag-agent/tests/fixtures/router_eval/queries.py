"""Labeled evaluation queries for the Fast Router
(`src/voice_rag/agents/router.py` — `docs/adr/0006-fast-router.md`).

Each entry maps an utterance to its expected `Route`. `category` splits
queries into three kinds, so `scripts/evaluate_router.py` can report
accuracy honestly rather than as one aggregate number:

- `"canonical"`: close to the router's own heuristic patterns/canonical
  similarity examples — a sanity baseline, expected to be easy.
- `"novel_phrasing"`: the same intent, worded differently from anything
  the router was built against — the real test of generalization.
- `"edge_case"`: deliberately tricky — greeting-prefixed real requests,
  casing/punctuation variation, genuinely ambiguous phrasing, empty/
  gibberish input, and a couple of items expected to be *hard* (not
  cherry-picked to pass) so the measured accuracy is honest, not
  inflated.

Deliberately not exhaustive of every possible phrasing — 80 items across
4 routes at 20 each, enough to measure real accuracy/false-rate numbers,
not a claim of production-scale coverage. See the ADR's "Limits."
"""

from __future__ import annotations

from typing import TypedDict


class EvalQuery(TypedDict):
    query: str
    expected_route: str  # Route.value: "fast" | "rag" | "tool" | "fallback"
    category: str  # "canonical" | "novel_phrasing" | "edge_case"


EVAL_QUERIES: list[EvalQuery] = [
    # ================= FAST =================
    {"query": "hi", "expected_route": "fast", "category": "canonical"},
    {"query": "hello", "expected_route": "fast", "category": "canonical"},
    {"query": "hey there", "expected_route": "fast", "category": "canonical"},
    {"query": "good morning", "expected_route": "fast", "category": "canonical"},
    {"query": "thanks", "expected_route": "fast", "category": "canonical"},
    {"query": "thank you", "expected_route": "fast", "category": "canonical"},
    {"query": "bye", "expected_route": "fast", "category": "canonical"},
    {"query": "goodbye", "expected_route": "fast", "category": "canonical"},
    {"query": "ok great", "expected_route": "fast", "category": "canonical"},
    {"query": "got it", "expected_route": "fast", "category": "canonical"},
    {"query": "hiya", "expected_route": "fast", "category": "novel_phrasing"},
    {"query": "cheers", "expected_route": "fast", "category": "novel_phrasing"},
    {"query": "appreciate it", "expected_route": "fast", "category": "novel_phrasing"},
    {"query": "sounds great, thanks", "expected_route": "fast", "category": "novel_phrasing"},
    {"query": "take it easy", "expected_route": "fast", "category": "novel_phrasing"},
    {"query": "Hi.", "expected_route": "fast", "category": "edge_case"},
    {"query": "  HELLO  ", "expected_route": "fast", "category": "edge_case"},
    {"query": "ok.", "expected_route": "fast", "category": "edge_case"},
    {"query": "yep", "expected_route": "fast", "category": "edge_case"},
    {"query": "nope", "expected_route": "fast", "category": "edge_case"},
    # ================= RAG =================
    {"query": "what is your return policy", "expected_route": "rag", "category": "canonical"},
    {"query": "how do I reset my password", "expected_route": "rag", "category": "canonical"},
    {"query": "what are your business hours", "expected_route": "rag", "category": "canonical"},
    {"query": "where is your store located", "expected_route": "rag", "category": "canonical"},
    {"query": "how does the warranty work", "expected_route": "rag", "category": "canonical"},
    {
        "query": "what payment methods do you accept",
        "expected_route": "rag",
        "category": "canonical",
    },
    {"query": "do you offer refunds", "expected_route": "rag", "category": "canonical"},
    {
        "query": "can you tell me about your refund process",
        "expected_route": "rag",
        "category": "novel_phrasing",
    },
    {
        "query": "I need help understanding the warranty terms",
        "expected_route": "rag",
        "category": "novel_phrasing",
    },
    {"query": "what times are you open", "expected_route": "rag", "category": "novel_phrasing"},
    {
        "query": "is there a physical store I can visit",
        "expected_route": "rag",
        "category": "novel_phrasing",
    },
    {
        "query": "explain how shipping costs are calculated",
        "expected_route": "rag",
        "category": "novel_phrasing",
    },
    {
        "query": "hi, what is your return policy",
        "expected_route": "rag",
        "category": "edge_case",
    },
    {
        "query": "quick question - do you ship internationally",
        "expected_route": "rag",
        "category": "edge_case",
    },
    {
        "query": "so um, how does billing work exactly",
        "expected_route": "rag",
        "category": "edge_case",
    },
    {"query": "What's your policy on returns?", "expected_route": "rag", "category": "edge_case"},
    {
        "query": "Could you explain the premium plan benefits",
        "expected_route": "rag",
        "category": "edge_case",
    },
    {
        "query": "how long does shipping usually take",
        "expected_route": "rag",
        "category": "edge_case",
    },
    {
        "query": "what's included in the basic plan versus the premium one",
        "expected_route": "rag",
        "category": "edge_case",
    },
    {
        "query": "can I use more than one discount code at checkout",
        "expected_route": "rag",
        "category": "edge_case",
    },
    # ================= TOOL =================
    {"query": "cancel my subscription", "expected_route": "tool", "category": "canonical"},
    {"query": "track my package", "expected_route": "tool", "category": "canonical"},
    {"query": "check my order status", "expected_route": "tool", "category": "canonical"},
    {"query": "book an appointment", "expected_route": "tool", "category": "canonical"},
    {"query": "update my account", "expected_route": "tool", "category": "canonical"},
    {
        "query": "what is the status of my delivery",
        "expected_route": "tool",
        "category": "canonical",
    },
    {"query": "reschedule my reservation", "expected_route": "tool", "category": "canonical"},
    {
        "query": "I'd like to cancel my order",
        "expected_route": "tool",
        "category": "novel_phrasing",
    },
    {
        "query": "please reschedule my delivery",
        "expected_route": "tool",
        "category": "novel_phrasing",
    },
    {
        "query": "can you look up my account balance",
        "expected_route": "tool",
        "category": "novel_phrasing",
    },
    {
        "query": "I need to change my billing address",
        "expected_route": "tool",
        "category": "novel_phrasing",
    },
    {
        "query": "set up a callback for tomorrow",
        "expected_route": "tool",
        "category": "novel_phrasing",
    },
    {
        "query": "hey, can you check on my order",
        "expected_route": "tool",
        "category": "edge_case",
    },
    {"query": "cancel please", "expected_route": "tool", "category": "edge_case"},
    {"query": "where's my package", "expected_route": "tool", "category": "edge_case"},
    {"query": "status of order 12345", "expected_route": "tool", "category": "edge_case"},
    {"query": "book me a slot next tuesday", "expected_route": "tool", "category": "edge_case"},
    {
        "query": "can you cancel that order I placed yesterday",
        "expected_route": "tool",
        "category": "edge_case",
    },
    {
        "query": "I want to change my delivery address for my order",
        "expected_route": "tool",
        "category": "edge_case",
    },
    {
        "query": "can I get a callback about my account",
        "expected_route": "tool",
        "category": "edge_case",
    },
    # ================= FALLBACK =================
    {
        "query": "what's the weather like today",
        "expected_route": "fallback",
        "category": "canonical",
    },
    {"query": "tell me a joke", "expected_route": "fallback", "category": "canonical"},
    {"query": "are you a real person", "expected_route": "fallback", "category": "canonical"},
    {"query": "what is 2+2", "expected_route": "fallback", "category": "canonical"},
    {"query": "who won the game last night", "expected_route": "fallback", "category": "canonical"},
    {"query": "sing me a song", "expected_route": "fallback", "category": "canonical"},
    {
        "query": "what's your favorite color",
        "expected_route": "fallback",
        "category": "canonical",
    },
    {
        "query": "is it going to rain tomorrow",
        "expected_route": "fallback",
        "category": "novel_phrasing",
    },
    {"query": "make me laugh", "expected_route": "fallback", "category": "novel_phrasing"},
    {"query": "do you have feelings", "expected_route": "fallback", "category": "novel_phrasing"},
    {
        "query": "what's your favorite movie",
        "expected_route": "fallback",
        "category": "novel_phrasing",
    },
    {"query": "play some music", "expected_route": "fallback", "category": "novel_phrasing"},
    {"query": "", "expected_route": "fallback", "category": "edge_case"},
    # Non-empty but unintelligible (e.g. a garbled STT transcription) is
    # expected RAG, not FALLBACK -- deliberately distinct from the truly
    # empty case above. Matches agents/router.py's own documented design:
    # RAG is the default for anything not confidently classified,
    # including gibberish; only a genuinely empty transcript is FALLBACK.
    {"query": "asdkjhaskjd", "expected_route": "rag", "category": "edge_case"},
    {
        "query": "can you help me with my math homework",
        "expected_route": "fallback",
        "category": "edge_case",
    },
    {
        "query": "what's trending on social media",
        "expected_route": "fallback",
        "category": "edge_case",
    },
    {
        "query": "recommend a good restaurant nearby",
        "expected_route": "fallback",
        "category": "edge_case",
    },
    {"query": "are you a robot", "expected_route": "fallback", "category": "edge_case"},
    {
        "query": "who is the president of the united states",
        "expected_route": "fallback",
        "category": "edge_case",
    },
    {
        "query": "what's the meaning of life",
        "expected_route": "fallback",
        "category": "edge_case",
    },
]
