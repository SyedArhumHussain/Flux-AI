import pytest
from pydantic import ValidationError

from voice_rag.cache.config import CacheConfig
from voice_rag.rag.embeddings import LocalHashingEmbeddingProvider, OpenAIEmbeddingProvider


def test_defaults_are_valid():
    config = CacheConfig()
    assert config.enabled is True
    assert config.default_namespace == "default"
    assert config.semantic_similarity_threshold > 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"session_ttl_seconds": 0},
        {"session_max_turns": 0},
        {"session_max_sessions": 0},
        {"response_ttl_seconds": -1},
        {"response_max_entries": 0},
        {"semantic_ttl_seconds": 0},
        {"semantic_max_entries": 0},
        {"semantic_embedding_provider": "cohere"},
        {"semantic_similarity_threshold": 0.0},
        {"semantic_similarity_threshold": 1.5},
    ],
)
def test_rejects_invalid_values(kwargs):
    with pytest.raises(ValidationError):
        CacheConfig(**kwargs)


def test_from_env_reads_overrides(monkeypatch):
    monkeypatch.setenv("CACHE_ENABLED", "false")
    monkeypatch.setenv("CACHE_DEFAULT_NAMESPACE", "tenant-a")
    monkeypatch.setenv("CACHE_SESSION_TTL_SECONDS", "60")
    monkeypatch.setenv("CACHE_RESPONSE_MAX_ENTRIES", "10")
    monkeypatch.setenv("CACHE_SEMANTIC_THRESHOLD", "0.5")
    monkeypatch.setenv("CACHE_SEMANTIC_EMBEDDING_DIMENSION", "64")

    config = CacheConfig.from_env()

    assert config.enabled is False
    assert config.default_namespace == "tenant-a"
    assert config.session_ttl_seconds == 60
    assert config.response_max_entries == 10
    assert config.semantic_similarity_threshold == 0.5
    assert config.semantic_embedding_dimension == 64


def test_from_env_falls_back_to_defaults_when_unset(monkeypatch):
    for var in [
        "CACHE_ENABLED",
        "CACHE_DEFAULT_NAMESPACE",
        "CACHE_SESSION_TTL_SECONDS",
        "CACHE_SEMANTIC_THRESHOLD",
    ]:
        monkeypatch.delenv(var, raising=False)
    config = CacheConfig.from_env()
    assert config == CacheConfig()


def test_build_semantic_embedder_local_by_default():
    config = CacheConfig()
    embedder = config.build_semantic_embedder()
    assert isinstance(embedder, LocalHashingEmbeddingProvider)
    assert embedder.dimension == config.semantic_embedding_dimension


def test_build_semantic_embedder_openai_when_configured():
    config = CacheConfig(semantic_embedding_provider="openai", openai_api_key="sk-fake")
    embedder = config.build_semantic_embedder()
    assert isinstance(embedder, OpenAIEmbeddingProvider)
