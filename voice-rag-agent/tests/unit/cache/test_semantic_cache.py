import math

import pytest

from voice_rag.cache.semantic_cache import SemanticCache
from voice_rag.cache.types import CachedResponse
from voice_rag.rag.embeddings import LocalHashingEmbeddingProvider


class FakeEmbedder:
    """A small, hand-built embedding space with exact, predictable cosine
    scores — independent of `cache/config.py`'s tuned threshold constant,
    so these tests keep testing `SemanticCache`'s own logic (best-match
    selection, threshold gate, TTL, eviction) even if that constant is
    re-tuned later by a future evaluation run."""

    dimension = 2

    _VECTORS = {
        "query one": (1.0, 0.0),
        "query one paraphrase": (0.9, math.sqrt(1 - 0.9**2)),  # cosine 0.90 vs "query one"
        "totally different topic": (0.0, 1.0),  # cosine 0.00 vs "query one"
    }

    def embed_query(self, text: str) -> list[float]:
        return list(self._VECTORS[text])


def make_response(query: str = "query one") -> CachedResponse:
    return CachedResponse(
        query=query,
        response_text=f"answer to {query}",
        response_is_grounded=True,
        retrieved_chunks=[],
        created_at=0.0,
        expires_at=1000.0,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": 0.0},
        {"threshold": 1.5},
        {"ttl_seconds": 0},
        {"max_entries_per_namespace": 0},
    ],
)
def test_rejects_invalid_construction(kwargs):
    defaults = {"threshold": 0.5, "ttl_seconds": 100.0, "max_entries_per_namespace": 10}
    defaults.update(kwargs)
    with pytest.raises(ValueError):
        SemanticCache(FakeEmbedder(), **defaults)


def test_miss_on_empty_cache():
    cache = SemanticCache(FakeEmbedder(), threshold=0.5)
    assert cache.get("ns", "query one") is None
    assert cache.metrics.misses == 1


def test_hit_above_threshold():
    cache = SemanticCache(FakeEmbedder(), threshold=0.5)
    cache.set("ns", "query one", make_response("query one"))

    hit = cache.get("ns", "query one paraphrase")  # cosine 0.90 >= 0.5

    assert hit is not None
    response, score = hit
    assert response.response_text == "answer to query one"
    assert score == pytest.approx(0.9)
    assert cache.metrics.hits == 1


def test_miss_below_threshold():
    cache = SemanticCache(FakeEmbedder(), threshold=0.5)
    cache.set("ns", "query one", make_response("query one"))

    assert cache.get("ns", "totally different topic") is None  # cosine 0.00 < 0.5
    assert cache.metrics.misses == 1


def test_threshold_is_inclusive():
    cache = SemanticCache(FakeEmbedder(), threshold=0.9)
    cache.set("ns", "query one", make_response("query one"))
    assert cache.get("ns", "query one paraphrase") is not None  # cosine exactly 0.90


def test_best_match_wins_among_multiple_entries():
    cache = SemanticCache(FakeEmbedder(), threshold=0.01)
    cache.set("ns", "totally different topic", make_response("totally different topic"))
    cache.set("ns", "query one", make_response("query one"))

    hit = cache.get("ns", "query one paraphrase")

    response, score = hit
    assert response.query == "query one"  # closer match (0.90) beats the other entry (0.00)
    assert score == pytest.approx(0.9)


def test_ttl_expiration():
    cache = SemanticCache(FakeEmbedder(), threshold=0.5, ttl_seconds=10.0)
    cache.set("ns", "query one", make_response("query one"), now=0.0)

    assert cache.get("ns", "query one paraphrase", now=5.0) is not None
    assert cache.get("ns", "query one paraphrase", now=15.0) is None
    assert cache.metrics.evictions == 1
    assert cache.metrics.expirations == 1


def test_max_entries_evicts_least_recently_used_per_namespace():
    cache = SemanticCache(FakeEmbedder(), threshold=0.01, max_entries_per_namespace=2)
    cache.set("ns", "totally different topic", make_response("totally different topic"))
    cache.set("ns", "query one", make_response("query one"))
    cache.set("ns", "query one paraphrase", make_response("query one paraphrase"))  # evicts oldest

    assert len(cache) == 2
    assert cache.metrics.evictions == 1


def test_namespace_isolation():
    cache = SemanticCache(FakeEmbedder(), threshold=0.5)
    cache.set("tenant-a", "query one", make_response("tenant-a answer"))
    # tenant-b has never cached anything -- a lookup there must not see tenant-a's entry.
    assert cache.get("tenant-b", "query one paraphrase") is None
    assert cache.get("tenant-a", "query one paraphrase") is not None


def test_invalidate_namespace_removes_only_that_namespace():
    cache = SemanticCache(FakeEmbedder(), threshold=0.5)
    cache.set("tenant-a", "query one", make_response("query one"))
    cache.set("tenant-b", "query one", make_response("query one"))

    cache.invalidate_namespace("tenant-a")

    assert cache.get("tenant-a", "query one paraphrase") is None
    assert cache.get("tenant-b", "query one paraphrase") is not None


def test_clear_removes_everything():
    cache = SemanticCache(FakeEmbedder(), threshold=0.5)
    cache.set("ns", "query one", make_response("query one"))
    cache.clear()
    assert len(cache) == 0


# -- Sanity check against the real, empirically-tuned default config -----


def test_real_embedder_and_shipped_threshold_catch_a_known_paraphrase():
    """Guards against the shipped default drifting silently — uses one
    of `tests/fixtures/cache_eval/queries.py`'s own labeled paraphrase
    pairs (score 0.667 at 256-dim, comfortably above the 0.46 default —
    see `docs/adr/0007-multi-tier-caching.md` "Evaluation")."""
    from voice_rag.cache.config import DEFAULT_SEMANTIC_SIMILARITY_THRESHOLD

    cache = SemanticCache(
        LocalHashingEmbeddingProvider(dimension=256),
        threshold=DEFAULT_SEMANTIC_SIMILARITY_THRESHOLD,
    )
    cache.set("ns", "How do I update my billing address?", make_response("billing address"))

    hit = cache.get("ns", "How can I change my billing address?")
    assert hit is not None


def test_real_embedder_and_shipped_threshold_reject_a_known_hard_negative():
    """The mirror image: a labeled `hard_negative` pair (shares real
    vocabulary, different question) must NOT hit at the shipped
    threshold — this is the correctness property the whole threshold
    sweep was chosen to protect (docs/adr/0007-multi-tier-caching.md)."""
    from voice_rag.cache.config import DEFAULT_SEMANTIC_SIMILARITY_THRESHOLD

    cache = SemanticCache(
        LocalHashingEmbeddingProvider(dimension=256),
        threshold=DEFAULT_SEMANTIC_SIMILARITY_THRESHOLD,
    )
    cache.set("ns", "What is your return policy?", make_response("return policy"))

    hit = cache.get("ns", "How long do I have to request a refund?")
    assert hit is None
