import time

import pytest

from voice_rag.cache.response_cache import ResponseCache, normalize_query
from voice_rag.cache.types import CachedResponse


def make_response(query: str = "q", *, created_at: float | None = None, ttl: float = 100.0):
    # Real `time.monotonic()` by default (not a simulated 0.0) -- tests
    # that don't pass an explicit `now=` to `ResponseCache.get()`/`.set()`
    # (most of them) fall back to real `time.monotonic()` internally, so
    # a hardcoded `created_at=0.0` would already read as expired against
    # any real clock. TTL-specific tests pass explicit `created_at=`/`now=`.
    created_at = created_at if created_at is not None else time.monotonic()
    return CachedResponse(
        query=query,
        response_text=f"answer to {query}",
        response_is_grounded=True,
        retrieved_chunks=[{"text": "fact", "source": "doc.md", "score": 0.9}],
        created_at=created_at,
        expires_at=created_at + ttl,
    )


@pytest.mark.parametrize("kwargs", [{"ttl_seconds": 0}, {"max_entries": 0}])
def test_rejects_invalid_construction(kwargs):
    defaults = {"ttl_seconds": 100.0, "max_entries": 10}
    defaults.update(kwargs)
    with pytest.raises(ValueError):
        ResponseCache(**defaults)


def test_normalize_query_matches_router_style_normalization():
    assert normalize_query("What is your return policy?") == normalize_query(
        "what is your return policy"
    )
    assert normalize_query("  Hello!!!  ") == "hello"


def test_miss_for_unknown_query():
    cache = ResponseCache(ttl_seconds=100.0, max_entries=10)
    assert cache.get("ns", "unasked question") is None
    assert cache.metrics.misses == 1


def test_set_then_get_is_a_hit():
    cache = ResponseCache(ttl_seconds=100.0, max_entries=10)
    response = make_response("What is your return policy?")
    cache.set("ns", "What is your return policy?", response)

    hit = cache.get("ns", "What is your return policy?")
    assert hit == response
    assert cache.metrics.hits == 1


def test_exact_match_is_normalization_insensitive():
    cache = ResponseCache(ttl_seconds=100.0, max_entries=10)
    response = make_response("What is your return policy?")
    cache.set("ns", "What is your return policy?", response)

    assert cache.get("ns", "what is your return policy") is not None
    assert cache.get("ns", "  WHAT IS YOUR RETURN POLICY?  ") is not None


def test_near_paraphrase_is_not_an_exact_match():
    cache = ResponseCache(ttl_seconds=100.0, max_entries=10)
    cache.set("ns", "What is your return policy?", make_response("What is your return policy?"))
    assert cache.get("ns", "What's your policy on returns?") is None


def test_ttl_expiration():
    cache = ResponseCache(ttl_seconds=10.0, max_entries=10)
    cache.set("ns", "q", make_response("q", created_at=0.0, ttl=10.0), now=0.0)

    assert cache.get("ns", "q", now=5.0) is not None
    assert cache.get("ns", "q", now=15.0) is None
    assert cache.metrics.evictions == 1
    assert cache.metrics.expirations == 1


def test_lru_eviction_at_capacity():
    cache = ResponseCache(ttl_seconds=100.0, max_entries=2)
    cache.set("ns", "q1", make_response("q1"))
    cache.set("ns", "q2", make_response("q2"))
    cache.set("ns", "q3", make_response("q3"))  # evicts q1 (least recently used)

    assert cache.get("ns", "q1") is None
    assert cache.get("ns", "q2") is not None
    assert cache.get("ns", "q3") is not None
    assert cache.metrics.evictions == 1
    assert len(cache) == 2


def test_get_refreshes_lru_order():
    cache = ResponseCache(ttl_seconds=100.0, max_entries=2)
    cache.set("ns", "q1", make_response("q1"))
    cache.set("ns", "q2", make_response("q2"))
    cache.get("ns", "q1")  # touch q1, making q2 the least-recently-used
    cache.set("ns", "q3", make_response("q3"))  # should evict q2, not q1

    assert cache.get("ns", "q1") is not None
    assert cache.get("ns", "q2") is None


def test_namespace_isolation():
    cache = ResponseCache(ttl_seconds=100.0, max_entries=10)
    cache.set("tenant-a", "same question", make_response("a-answer"))
    cache.set("tenant-b", "same question", make_response("b-answer"))

    hit_a = cache.get("tenant-a", "same question")
    hit_b = cache.get("tenant-b", "same question")
    assert hit_a.response_text == "answer to a-answer"
    assert hit_b.response_text == "answer to b-answer"


def test_invalidate_removes_one_entry():
    cache = ResponseCache(ttl_seconds=100.0, max_entries=10)
    cache.set("ns", "q1", make_response("q1"))
    cache.set("ns", "q2", make_response("q2"))

    cache.invalidate("ns", "q1")

    assert cache.get("ns", "q1") is None
    assert cache.get("ns", "q2") is not None


def test_invalidate_namespace_removes_only_that_namespace():
    cache = ResponseCache(ttl_seconds=100.0, max_entries=10)
    cache.set("tenant-a", "q", make_response("q"))
    cache.set("tenant-b", "q", make_response("q"))

    cache.invalidate_namespace("tenant-a")

    assert cache.get("tenant-a", "q") is None
    assert cache.get("tenant-b", "q") is not None


def test_clear_removes_everything():
    cache = ResponseCache(ttl_seconds=100.0, max_entries=10)
    cache.set("ns", "q", make_response("q"))
    cache.clear()
    assert len(cache) == 0
