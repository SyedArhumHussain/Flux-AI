from voice_rag.cache.config import CacheConfig
from voice_rag.cache.manager import CacheManager, build_cache_manager


def make_manager(**overrides) -> CacheManager:
    config = CacheConfig(
        semantic_similarity_threshold=0.3,
        semantic_embedding_dimension=64,
        **overrides,
    )
    return build_cache_manager(config)


def test_lookup_miss_when_nothing_cached():
    manager = make_manager()
    assert manager.lookup_response("what is your return policy") is None


def test_store_then_lookup_is_an_l2_hit():
    manager = make_manager()
    manager.store_response(
        "What is your return policy?",
        response_text="We accept returns within 30 days.",
        response_is_grounded=True,
        retrieved_chunks=[{"text": "30 days", "source": "policy.md", "score": 0.9}],
    )

    result = manager.lookup_response("what is your return policy")  # normalization-equivalent

    assert result is not None
    assert result.tier == "l2"
    assert result.similarity == 1.0
    assert result.response.response_text == "We accept returns within 30 days."


def test_paraphrase_falls_through_to_l3():
    manager = make_manager()
    manager.store_response(
        "How do I update my billing address?",
        response_text="Go to account settings.",
        response_is_grounded=True,
        retrieved_chunks=[],
    )

    result = manager.lookup_response("How can I change my billing address?")

    assert result is not None
    assert result.tier == "l3"
    assert result.response.response_text == "Go to account settings."


def test_l2_is_tried_before_l3_and_short_circuits_it():
    """An exact repeat must return the L2 hit without touching L3 at all
    — proven by making the semantic tier's embedder raise if it's ever
    called, the same "prove the skip, don't just assert it" pattern
    `tests/unit/test_graph.py` uses for the router's non-RAG routes."""

    class _ExplodingEmbedder:
        dimension = 64

        def embed_query(self, text: str) -> list[float]:
            raise AssertionError("L3 should not be consulted when L2 already hit")

    manager = make_manager()
    manager.store_response(
        "What is your return policy?",
        response_text="30 days.",
        response_is_grounded=True,
        retrieved_chunks=[],
    )
    # store_response() itself calls semantic.set() (embeds once) -- swap
    # the embedder in *after* seeding, so only the lookup path is proven.
    manager.semantic.embedder = _ExplodingEmbedder()

    result = manager.lookup_response("what is your return policy")
    assert result.tier == "l2"


def test_lookup_respects_namespace_isolation():
    manager = make_manager()
    manager.store_response(
        "What is your return policy?",
        response_text="Tenant A's policy.",
        response_is_grounded=True,
        retrieved_chunks=[],
        namespace="tenant-a",
    )

    assert manager.lookup_response("What is your return policy?", namespace="tenant-b") is None
    hit = manager.lookup_response("What is your return policy?", namespace="tenant-a")
    assert hit.response.response_text == "Tenant A's policy."


def test_disabled_cache_never_hits():
    manager = make_manager(enabled=False)
    manager.store_response(
        "What is your return policy?",
        response_text="30 days.",
        response_is_grounded=True,
        retrieved_chunks=[],
    )
    assert manager.lookup_response("What is your return policy?") is None


def test_record_turn_populates_session_history():
    manager = make_manager()
    manager.record_turn("session-1", "hi", "hello there")
    history = manager.session.get_history(manager.config.default_namespace, "session-1")
    assert history == [{"query": "hi", "response": "hello there"}]


def test_invalidate_session_only_clears_l1():
    manager = make_manager()
    manager.record_turn("session-1", "hi", "hello there")
    manager.store_response(
        "What is your return policy?",
        response_text="30 days.",
        response_is_grounded=True,
        retrieved_chunks=[],
    )

    manager.invalidate_session("session-1")

    assert manager.session.get_history(manager.config.default_namespace, "session-1") == []
    assert manager.lookup_response("What is your return policy?") is not None


def test_invalidate_namespace_clears_all_three_tiers():
    manager = make_manager()
    manager.record_turn("session-1", "hi", "hello there", namespace="tenant-a")
    manager.store_response(
        "What is your return policy?",
        response_text="30 days.",
        response_is_grounded=True,
        retrieved_chunks=[],
        namespace="tenant-a",
    )

    manager.invalidate_namespace("tenant-a")

    assert manager.session.get_history("tenant-a", "session-1") == []
    assert manager.lookup_response("What is your return policy?", namespace="tenant-a") is None


def test_clear_all_resets_every_tier():
    manager = make_manager()
    manager.record_turn("session-1", "hi", "hello there")
    manager.store_response("q", response_text="a", response_is_grounded=True, retrieved_chunks=[])
    manager.clear_all()
    assert len(manager.session) == 0
    assert len(manager.responses) == 0
    assert len(manager.semantic) == 0


def test_metrics_aggregates_all_three_tiers():
    manager = make_manager()
    manager.lookup_response("miss")  # l2 miss, l3 miss
    manager.store_response("q", response_text="a", response_is_grounded=True, retrieved_chunks=[])
    manager.lookup_response("q")  # l2 hit

    metrics = manager.metrics()
    assert set(metrics) == {"l1_session", "l2_response", "l3_semantic"}
    assert metrics["l2_response"]["hits"] == 1
    assert metrics["l2_response"]["misses"] == 1


def test_store_response_writes_both_l2_and_l3():
    manager = make_manager()
    manager.store_response(
        "How do I update my billing address?",
        response_text="Go to account settings.",
        response_is_grounded=True,
        retrieved_chunks=[],
    )
    assert len(manager.responses) == 1
    assert len(manager.semantic) == 1
