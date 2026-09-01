"""Unit tests for `agents/router.py` — pure classification logic, no
network, no LLM call, no graph involved. See `tests/unit/test_graph.py`
("router dispatch") for the conditional-edge wiring, and
`scripts/evaluate_router.py` / `tests/fixtures/router_eval/` for the
accuracy/latency evaluation this ADR's numbers come from.
"""

from __future__ import annotations

from voice_rag.agents.router import (
    Route,
    classify_by_heuristic,
    classify_by_similarity,
    route_query,
)

# -- classify_by_heuristic: FAST --


def test_heuristic_classifies_common_greetings_as_fast():
    for text in ["hi", "hello", "hey", "hello there", "good morning", "howdy"]:
        decision = classify_by_heuristic(text)
        assert decision is not None, text
        assert decision.route is Route.FAST
        assert decision.matched_pattern == "greeting"


def test_heuristic_classifies_farewells_and_thanks_as_fast():
    assert classify_by_heuristic("bye").route is Route.FAST
    assert classify_by_heuristic("see you later").route is Route.FAST
    assert classify_by_heuristic("thanks!").route is Route.FAST
    assert classify_by_heuristic("thank you very much").route is Route.FAST


def test_heuristic_is_case_and_punctuation_insensitive():
    assert classify_by_heuristic("HELLO").route is Route.FAST
    assert classify_by_heuristic("Hello!").route is Route.FAST
    assert classify_by_heuristic("  hi  ").route is Route.FAST


def test_heuristic_fast_requires_the_whole_utterance_to_match():
    """A greeting prefix on a real request must NOT be classified FAST —
    the FAST tier itself must decline (fall through past it, to the
    broader TOOL/FALLBACK checks, or to `None` if nothing else matches
    either) rather than matching on the leading "hi"/"hello" alone.
    `test_heuristic_tool_matches_even_with_a_greeting_prefix` covers the
    case where TOOL picks it up after FAST declines; this test covers the
    case where nothing does."""
    assert classify_by_heuristic("hi, can you check my order status").route is Route.TOOL
    assert classify_by_heuristic("hello, what is your return policy") is None


# -- classify_by_heuristic: TOOL --


def test_heuristic_classifies_action_requests_as_tool():
    cases = [
        "can you check my order status",
        "track my package please",
        "cancel my subscription",
        "book an appointment for tomorrow",
        "what's the status of my delivery",
        "update my account information",
    ]
    for text in cases:
        decision = classify_by_heuristic(text)
        assert decision is not None, text
        assert decision.route is Route.TOOL, text


def test_heuristic_tool_matches_even_with_a_greeting_prefix():
    decision = classify_by_heuristic("hi, can you check my order please")
    assert decision is not None
    assert decision.route is Route.TOOL


# -- classify_by_heuristic: FALLBACK --


def test_heuristic_classifies_out_of_scope_topics_as_fallback():
    cases = [
        "what's the weather like today",
        "tell me a joke",
        "are you a real person",
        "what is 2+2",
    ]
    for text in cases:
        decision = classify_by_heuristic(text)
        assert decision is not None, text
        assert decision.route is Route.FALLBACK, text


def test_heuristic_empty_input_is_fallback():
    decision = classify_by_heuristic("")
    assert decision is not None
    assert decision.route is Route.FALLBACK
    assert decision.matched_pattern == "empty_input"
    assert classify_by_heuristic("   ").route is Route.FALLBACK


# -- classify_by_heuristic: no match (falls through to similarity) --


def test_heuristic_returns_none_for_genuine_questions():
    for text in [
        "what is your return policy",
        "how do I reset my password",
        "what are your business hours",
    ]:
        assert classify_by_heuristic(text) is None, text


# -- classify_by_similarity --


def test_similarity_routes_genuine_questions_to_rag():
    for text in [
        "what is your return policy",
        "how do I reset my password",
        "do you offer refunds on used items",
        "how long does international shipping take",
    ]:
        decision = classify_by_similarity(text)
        assert decision.route is Route.RAG, text
        assert decision.method == "similarity"


def test_similarity_defaults_to_rag_not_fallback_for_ambiguous_input():
    """Nothing close to any canonical example — per the module's own
    documented design (RAG is the safe default, not FALLBACK). The
    specific reason (`matched_pattern`) can be either "below the
    confidence threshold" or "no genuinely shared token" (the
    token-overlap gate) — both are legitimate "no confident match"
    outcomes; only the resulting route matters here."""
    decision = classify_by_similarity("asdkjaskjd qwerty zxcvbn")
    assert decision.route is Route.RAG
    assert decision.matched_pattern in {
        "below_confidence_threshold_defaulted_to_rag",
        "no_shared_token_defaulted_to_rag",
    }


def test_similarity_is_deterministic():
    text = "what is your return policy"
    first = classify_by_similarity(text)
    second = classify_by_similarity(text)
    assert first.route == second.route
    assert first.confidence == second.confidence


# -- route_query: the public orchestrator --


def test_route_query_prefers_heuristic_over_similarity():
    decision = route_query("hi")
    assert decision.method == "heuristic"
    assert decision.route is Route.FAST


def test_route_query_falls_through_to_similarity_when_heuristic_is_silent():
    decision = route_query("what is your return policy")
    assert decision.method == "similarity"
    assert decision.route is Route.RAG


def test_route_query_is_fully_deterministic():
    """Same input -> same output, every time — no network, no LLM, no
    randomness anywhere in the pipeline."""
    text = "can you check my order status"
    results = {route_query(text).route for _ in range(20)}
    assert results == {Route.RAG} or results == {Route.TOOL}
    # (phrased as a set-equality check rather than a bare `==` so a
    # flaky/non-deterministic implementation would show up as a set with
    # more than one element, not just an unlucky single assertion)
    assert len(results) == 1


def test_route_query_covers_all_four_routes_across_a_representative_sample():
    samples = {
        Route.FAST: "hello there",
        Route.RAG: "what is your return policy",
        Route.TOOL: "cancel my subscription",
        Route.FALLBACK: "tell me a joke",
    }
    for expected_route, text in samples.items():
        assert route_query(text).route is expected_route, text
