import pytest

from voice_rag.cache.session_cache import SessionCache


def make_cache(**kwargs) -> SessionCache:
    defaults = {"ttl_seconds": 100.0, "max_turns": 3, "max_sessions": 5}
    defaults.update(kwargs)
    return SessionCache(**defaults)


@pytest.mark.parametrize("kwargs", [{"ttl_seconds": 0}, {"max_turns": 0}, {"max_sessions": 0}])
def test_rejects_invalid_construction(kwargs):
    defaults = {"ttl_seconds": 100.0, "max_turns": 3, "max_sessions": 5}
    defaults.update(kwargs)
    with pytest.raises(ValueError):
        SessionCache(**defaults)


def test_get_history_is_empty_for_unknown_session():
    cache = make_cache()
    assert cache.get_history("ns", "unknown") == []
    assert cache.metrics.misses == 1


def test_append_and_get_history_round_trips():
    cache = make_cache()
    cache.append_turn("ns", "s1", {"query": "hi", "response": "hello"})
    cache.append_turn("ns", "s1", {"query": "bye", "response": "goodbye"})
    history = cache.get_history("ns", "s1")
    assert history == [
        {"query": "hi", "response": "hello"},
        {"query": "bye", "response": "goodbye"},
    ]
    assert cache.metrics.hits == 1


def test_history_is_bounded_to_max_turns():
    cache = make_cache(max_turns=2)
    for i in range(5):
        cache.append_turn("ns", "s1", {"query": f"q{i}"})
    history = cache.get_history("ns", "s1")
    assert history == [{"query": "q3"}, {"query": "q4"}]


def test_ttl_expiration_evicts_the_session():
    cache = make_cache(ttl_seconds=10.0)
    cache.append_turn("ns", "s1", {"query": "hi"}, now=0.0)
    assert cache.get_history("ns", "s1", now=5.0) == [{"query": "hi"}]  # still live, refreshes TTL
    assert cache.get_history("ns", "s1", now=16.0) == []  # 5.0 + 10.0 = 15.0, expired by 16.0
    assert cache.metrics.evictions == 1
    assert cache.metrics.expirations == 1


def test_max_sessions_evicts_the_least_recently_touched_session():
    cache = make_cache(max_sessions=2)
    cache.append_turn("ns", "s1", {"query": "a"}, now=0.0)
    cache.append_turn("ns", "s2", {"query": "b"}, now=1.0)
    cache.append_turn("ns", "s3", {"query": "c"}, now=2.0)  # evicts s1 (never touched again)

    assert cache.get_history("ns", "s1", now=3.0) == []
    assert cache.get_history("ns", "s2", now=3.0) == [{"query": "b"}]
    assert cache.get_history("ns", "s3", now=3.0) == [{"query": "c"}]
    assert len(cache) == 2


def test_tool_output_set_and_get():
    cache = make_cache()
    cache.set_tool_output("ns", "s1", "order_status", "order=42", {"status": "shipped"})
    assert cache.get_tool_output("ns", "s1", "order_status", "order=42") == {"status": "shipped"}
    assert cache.metrics.hits == 1


def test_tool_output_miss_for_unknown_key():
    cache = make_cache()
    cache.set_tool_output("ns", "s1", "order_status", "order=42", {"status": "shipped"})
    assert cache.get_tool_output("ns", "s1", "order_status", "order=99") is None
    assert cache.metrics.misses == 1


def test_namespace_isolation():
    cache = make_cache()
    cache.append_turn("tenant-a", "s1", {"query": "a"})
    cache.append_turn("tenant-b", "s1", {"query": "b"})  # same session_id, different tenant

    assert cache.get_history("tenant-a", "s1") == [{"query": "a"}]
    assert cache.get_history("tenant-b", "s1") == [{"query": "b"}]


def test_invalidate_session_removes_only_that_session():
    cache = make_cache()
    cache.append_turn("ns", "s1", {"query": "a"})
    cache.append_turn("ns", "s2", {"query": "b"})

    cache.invalidate_session("ns", "s1")

    assert cache.get_history("ns", "s1") == []
    assert cache.get_history("ns", "s2") == [{"query": "b"}]


def test_invalidate_namespace_removes_only_that_namespace():
    cache = make_cache()
    cache.append_turn("tenant-a", "s1", {"query": "a"})
    cache.append_turn("tenant-b", "s1", {"query": "b"})

    cache.invalidate_namespace("tenant-a")

    assert cache.get_history("tenant-a", "s1") == []
    assert cache.get_history("tenant-b", "s1") == [{"query": "b"}]


def test_clear_removes_everything():
    cache = make_cache()
    cache.append_turn("ns", "s1", {"query": "a"})
    cache.clear()
    assert len(cache) == 0
