"""The Fast Router: classifies an incoming turn into one of four routes
before any retrieval or generation happens.

See `docs/adr/0006-fast-router.md` for the full design and evaluation.
Two deterministic tiers, no LLM call:

1. **Heuristic** (`classify_by_heuristic`) — regex/keyword patterns for
   the unambiguous, high-precision cases: FAST (greetings, farewells,
   thanks, short acknowledgments — the *entire* utterance must match, a
   narrow closed set, so "hi, can you check my order" doesn't get
   misrouted just because it starts with "hi"), TOOL (action-verb +
   operation-noun patterns: "check my order," "cancel my subscription"),
   and FALLBACK (a short, deliberately conservative list of topics this
   agent has no business answering: weather, jokes, meta-questions about
   the assistant itself). Sub-microsecond, exact, and fully deterministic
   — same input always produces the same output.
2. **Similarity** (`classify_by_similarity`) — only reached when the
   heuristic tier found no confident match. Embeds the query with the
   same dependency-free `LocalHashingEmbeddingProvider` `rag/embeddings.py`
   already uses (a dedicated, smaller dimension here — the router's task
   is coarse 4-way clustering, not retrieval-grade precision), compares
   it by cosine similarity against a small set of canonical example
   utterances per route, and picks the best-scoring route above a
   confidence floor. Still fully deterministic (fixed examples, fixed
   embedding function — no randomness, no network) and still sub-
   millisecond (a few dozen dot products).

**RAG is the default**, not FALLBACK: when neither tier finds a
confident match, this routes to RAG rather than deflecting — the whole
point of the product is answering questions, and `generate_node` already
has its own grounded "I don't know" refusal for genuinely unanswerable
questions (CLAUDE.md rule 4). FALLBACK is reserved for cases the router
is *confident* this agent has no business attempting, not merely unsure
about — attempting is strictly safer than confidently declining, since
`generate_node`'s no-evidence path is itself equally deterministic and
non-fabricating.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

from voice_rag.rag.embeddings import LocalHashingEmbeddingProvider
from voice_rag.rag.tokenize import tokenize


class Route(str, Enum):  # noqa: UP042 - matches utils/latency.py:Stage's existing convention
    """The four turn-handling paths `agents/graph.py`'s conditional edges
    dispatch on. Values are what lands in `AgentState["route"]` — plain
    strings, since `AgentState` must stay flat/serializable
    (CLAUDE.md rule 2)."""

    FAST = "fast"
    RAG = "rag"
    TOOL = "tool"
    FALLBACK = "fallback"


@dataclass(frozen=True)
class RouteDecision:
    """The router's output for one turn — `route` is what matters for
    dispatch; the rest is diagnostic (surfaced into `AgentState` for
    observability and used by `tests/fixtures/router_eval/` /
    `scripts/evaluate_router.py` for error analysis)."""

    route: Route
    method: str  # "heuristic" | "similarity"
    confidence: float
    matched_pattern: str | None  # e.g. "greeting", or the winning example's route+index


# -- Tier 1: heuristics -------------------------------------------------

# FAST: the *entire* (stripped, lowercased, trailing punctuation ignored)
# utterance must match — deliberately narrow, so a real request that
# merely opens with a greeting ("hi, can you check my order") falls
# through to the broader TOOL/FALLBACK/similarity checks below instead of
# being misrouted as small talk.
_FAST_PATTERNS: dict[str, re.Pattern[str]] = {
    "greeting": re.compile(
        r"^(hi|hello|hey|hiya|howdy|yo)( there)?$|^good (morning|afternoon|evening)$"
    ),
    "farewell": re.compile(
        r"^(bye|goodbye|bye bye|see you( later)?|talk to you later|take care|"
        r"take it easy|have a good one)$"
    ),
    "thanks": re.compile(
        r"^(thanks|thank you|thanks a lot|thank you very much|thx|much appreciated|"
        r"cheers|appreciate it|sounds great,? thanks)$"
    ),
    "acknowledgment": re.compile(
        r"^(ok|okay|ok great|okay great|got it|sounds good|great|cool|alright|"
        r"perfect|understood|makes sense)$"
    ),
    "smalltalk": re.compile(r"^how are you( doing)?( today)?\??$|^what'?s up\??$"),
    "yes_no": re.compile(r"^(yes|yeah|yep|yup|no|nope|nah)$"),
}

# TOOL: an action verb plus an operation-noun, anywhere in the utterance
# — these don't need to be the whole message ("can you check my order
# status please" should still match).
_TOOL_PATTERNS: dict[str, re.Pattern[str]] = {
    "check_status": re.compile(
        r"\b(check|track|look ?up|find|what'?s the status of)\b.*\b(order|status|"
        r"account|balance|shipment|delivery|package|ticket|booking|reservation)\b"
    ),
    "cancel": re.compile(r"\bcancel\b.*\b(order|subscription|appointment|reservation|booking)\b"),
    "book_schedule": re.compile(
        r"\b(book|schedule|reschedule)\b.*\b(appointment|reservation|callback|meeting|order)\b"
    ),
    "update_account": re.compile(
        r"\b(update|change)\b.*\b(account|address|payment|billing|subscription|password)\b"
    ),
}

# FALLBACK: deliberately conservative — topics with no business being
# answered by this agent's knowledge base, or ones a knowledge-base
# search would waste a retrieval call on. Kept short on purpose (a wrong
# FALLBACK is a wrongly *declined* request; a wrong RAG default just
# costs one retrieval call and gets a grounded refusal anyway).
_FALLBACK_PATTERNS: dict[str, re.Pattern[str]] = {
    "weather": re.compile(r"\b(weather|going to rain|is it (going to )?(rain|snow)|forecast)\b"),
    "entertainment": re.compile(r"\b(tell me a joke|sing (me)? a song|play (some )?music)\b"),
    "meta_about_assistant": re.compile(
        r"\b(are you (a )?(real|human|robot|ai)|what'?s your (favorite|name))\b"
    ),
    "unrelated_trivia": re.compile(r"^\s*what is \d+\s*[+\-*/]\s*\d+\s*\??\s*$|\bwho won the\b"),
}


def _normalize(text: str) -> str:
    return re.sub(r"[.!?]+$", "", text.strip().lower())


# Generic filler words that pass `rag/tokenize.py`'s general-purpose
# stopword filter (they're real content words, not grammatical
# function words) but carry almost no discriminating signal for *this*
# task specifically -- "good"/"great"/"one" show up across FAST, RAG, and
# FALLBACK phrasings alike. Excluded only from the similarity tier's
# overlap gate (`classify_by_similarity`), not from tokenization itself
# (they still contribute to the cosine score normally; they just can't
# be the *sole* justification for trusting a match).
_WEAK_OVERLAP_WORDS = frozenset({"good", "great", "one", "please", "want", "need", "help", "like"})


def classify_by_heuristic(text: str) -> RouteDecision | None:
    """Tier 1: exact/substring pattern matching. Returns `None` (not a
    route) when nothing matches confidently — the caller falls through
    to `classify_by_similarity`."""
    normalized = _normalize(text)
    if not normalized:
        return RouteDecision(
            route=Route.FALLBACK, method="heuristic", confidence=1.0, matched_pattern="empty_input"
        )

    for name, pattern in _FAST_PATTERNS.items():
        if pattern.match(normalized):
            return RouteDecision(
                route=Route.FAST, method="heuristic", confidence=0.95, matched_pattern=name
            )

    for name, pattern in _TOOL_PATTERNS.items():
        if pattern.search(normalized):
            return RouteDecision(
                route=Route.TOOL, method="heuristic", confidence=0.9, matched_pattern=name
            )

    for name, pattern in _FALLBACK_PATTERNS.items():
        if pattern.search(normalized):
            return RouteDecision(
                route=Route.FALLBACK, method="heuristic", confidence=0.85, matched_pattern=name
            )

    return None


# -- Tier 2: embedding similarity ---------------------------------------

# Coarse 4-way clustering, not retrieval-grade precision -- a smaller
# hashing dimension than rag/'s default (4096) keeps this tier fast
# without needing that much resolution.
_ROUTER_EMBEDDING_DIMENSION = 256
# Lower than a first pass might suggest (0.2) is safe specifically
# *because* `classify_by_similarity`'s token-overlap gate independently
# filters pure hash-collision false positives -- with that gate in place,
# a real (if weak) shared-vocabulary match at a lower score is still
# genuine signal, not noise. See docs/adr/0006-fast-router.md.
_SIMILARITY_CONFIDENCE_THRESHOLD = 0.12

_CANONICAL_EXAMPLES: dict[Route, list[str]] = {
    Route.FAST: [
        "hi there how's it going",
        "good to hear from you",
        "thanks so much for your help",
        "that's great, appreciate it",
        "have a good one",
    ],
    Route.TOOL: [
        "can you check my order status",
        "track my package for me",
        "cancel my subscription please",
        "book an appointment for tomorrow at 3pm",
        "what is the status of my delivery",
        "update my account information",
        "schedule a callback for next week",
        "reschedule my reservation to friday",
    ],
    Route.FALLBACK: [
        "what's the weather like today",
        "tell me a joke",
        "who won the game last night",
        "can you sing me a song",
        "what's two plus two",
        "are you a real person",
        "what's your favorite color",
    ],
    Route.RAG: [
        "what is your return policy",
        "how do I reset my password",
        "what are your business hours",
        "where is your store located",
        "how does the warranty work",
        "what payment methods do you accept",
        "can you explain your shipping policy",
        "what is included in the premium plan",
        "do you offer refunds",
        "how long does shipping usually take",
    ],
}


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))  # both are already L2-normalized


@lru_cache
def _embedder() -> LocalHashingEmbeddingProvider:
    return LocalHashingEmbeddingProvider(dimension=_ROUTER_EMBEDDING_DIMENSION)


@lru_cache
def _example_embeddings() -> tuple[tuple[Route, str, tuple[float, ...]], ...]:
    """Every canonical example, embedded once and cached — computed at
    most once per process, not per routing decision."""
    embedder = _embedder()
    entries = []
    for route, examples in _CANONICAL_EXAMPLES.items():
        for example in examples:
            vector = embedder.embed_query(example)
            entries.append((route, example, tuple(vector)))
    return tuple(entries)


def classify_by_similarity(
    text: str, embedder: LocalHashingEmbeddingProvider | None = None
) -> RouteDecision:
    """Tier 2: cosine similarity against canonical per-route examples.
    Always returns a decision — defaults to RAG (not FALLBACK) when
    nothing scores above `_SIMILARITY_CONFIDENCE_THRESHOLD`; see the
    module docstring for why RAG, not FALLBACK, is the safe default.

    `embedder` is injectable for tests that want a fixed/fake embedding
    space; production call sites (`classify` below) use the cached
    default (`_embedder()`), computed once per process.
    Requires the winning example to share at least one real token
    (post-`tokenize()`) with the query — a low-dimensional hashing
    embedding can spike a spuriously high cosine score purely from
    hashed-bigram collisions between two phrases with *zero* actual words
    in common (confirmed empirically: `scripts/evaluate_router.py` caught
    gibberish input scoring 0.38 "confidence" against an unrelated TOOL
    example before this gate existed — see
    `docs/adr/0006-fast-router.md`). Requiring genuine lexical overlap
    doesn't cost real semantic matches (they almost always share a word)
    and directly eliminates that failure mode.
    """
    active_embedder = embedder if embedder is not None else _embedder()
    normalized = _normalize(text) or text
    query_vector = active_embedder.embed_query(normalized)
    query_tokens = set(tokenize(normalized))

    examples = _example_embeddings() if embedder is None else _embed_examples(embedder)
    best_route, best_example, best_score = Route.RAG, None, -1.0
    for route, example, vector in examples:
        score = _cosine_similarity(query_vector, list(vector))
        if score > best_score:
            best_route, best_example, best_score = route, example, score

    shared_tokens = (query_tokens & set(tokenize(best_example))) if best_example else set()
    shares_a_real_token = bool(shared_tokens - _WEAK_OVERLAP_WORDS)

    if best_score >= _SIMILARITY_CONFIDENCE_THRESHOLD and shares_a_real_token:
        return RouteDecision(
            route=best_route,
            method="similarity",
            confidence=max(0.0, min(1.0, best_score)),
            matched_pattern=best_example,
        )
    reason = (
        "no_shared_token_defaulted_to_rag"
        if shares_a_real_token is False and best_score >= _SIMILARITY_CONFIDENCE_THRESHOLD
        else "below_confidence_threshold_defaulted_to_rag"
    )
    return RouteDecision(
        route=Route.RAG,
        method="similarity",
        confidence=max(0.0, min(1.0, best_score)) if best_score > 0 else 0.0,
        matched_pattern=reason,
    )


def _embed_examples(
    embedder: LocalHashingEmbeddingProvider,
) -> tuple[tuple[Route, str, tuple[float, ...]], ...]:
    """Same as `_example_embeddings()` but against an injected embedder
    (test-only path — production always uses the cached default)."""
    entries = []
    for route, examples in _CANONICAL_EXAMPLES.items():
        for example in examples:
            vector = embedder.embed_query(example)
            entries.append((route, example, tuple(vector)))
    return tuple(entries)


# -- Public entry point --------------------------------------------------


def route_query(text: str) -> RouteDecision:
    """Classify `text` into a `RouteDecision`. Heuristic tier first
    (fast, exact, high-precision); embedding-similarity tier only if the
    heuristic tier found nothing confident. Deterministic end to end —
    same input always produces the same output, no network, no LLM call.
    """
    heuristic_decision = classify_by_heuristic(text)
    if heuristic_decision is not None:
        return heuristic_decision
    return classify_by_similarity(text)
