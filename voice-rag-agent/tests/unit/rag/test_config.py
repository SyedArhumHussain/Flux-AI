import pytest

from voice_rag.rag.chunking import ChunkingStrategy
from voice_rag.rag.config import RagConfig
from voice_rag.rag.embeddings import LocalHashingEmbeddingProvider, OpenAIEmbeddingProvider


def test_defaults():
    config = RagConfig()
    assert config.chunk_size == 400
    assert config.chunk_overlap == 50
    assert config.chunking_strategy == ChunkingStrategy.STRUCTURAL
    assert config.embedding_provider == "local"
    assert config.top_k == 8  # mirrors RAG_TOP_K default in .env.example
    assert config.score_threshold == 0.0
    assert config.bm25_k1 == 1.5
    assert config.bm25_b == 0.75
    assert config.rrf_k == 60
    assert config.hybrid_candidate_multiplier == 4
    assert config.hybrid_min_candidate_k == 20
    assert config.dedup_similarity_threshold == 0.92


def test_chunk_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        RagConfig(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        RagConfig(chunk_size=100, chunk_overlap=150)


def test_rejects_unknown_embedding_provider():
    with pytest.raises(ValueError):
        RagConfig(embedding_provider="pinecone-magic")


def test_rejects_nonpositive_rrf_k():
    with pytest.raises(ValueError):
        RagConfig(rrf_k=0)
    with pytest.raises(ValueError):
        RagConfig(rrf_k=-1)


def test_rejects_out_of_range_dedup_similarity_threshold():
    with pytest.raises(ValueError):
        RagConfig(dedup_similarity_threshold=0.0)
    with pytest.raises(ValueError):
        RagConfig(dedup_similarity_threshold=1.5)


def test_rejects_invalid_bm25_params():
    with pytest.raises(ValueError):
        RagConfig(bm25_k1=-0.1)
    with pytest.raises(ValueError):
        RagConfig(bm25_b=1.5)
    with pytest.raises(ValueError):
        RagConfig(bm25_b=-0.1)


def test_build_embedder_local():
    config = RagConfig(embedding_provider="local", embedding_dimension=64)
    embedder = config.build_embedder()
    assert isinstance(embedder, LocalHashingEmbeddingProvider)
    assert embedder.dimension == 64


def test_build_embedder_openai():
    config = RagConfig(embedding_provider="openai", embedding_model="text-embedding-3-small")
    embedder = config.build_embedder()
    assert isinstance(embedder, OpenAIEmbeddingProvider)
    assert embedder.model == "text-embedding-3-small"


def test_from_env_reads_overrides(monkeypatch):
    monkeypatch.setenv("RAG_CHUNK_SIZE", "250")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "25")
    monkeypatch.setenv("RAG_TOP_K", "3")
    monkeypatch.setenv("RAG_SCORE_THRESHOLD", "0.2")
    monkeypatch.setenv("RAG_EMBEDDING_PROVIDER", "local")

    config = RagConfig.from_env()

    assert config.chunk_size == 250
    assert config.chunk_overlap == 25
    assert config.top_k == 3
    assert config.score_threshold == 0.2


def test_from_env_reads_hybrid_overrides(monkeypatch):
    monkeypatch.setenv("RAG_BM25_K1", "1.2")
    monkeypatch.setenv("RAG_BM25_B", "0.5")
    monkeypatch.setenv("RAG_RRF_K", "30")
    monkeypatch.setenv("RAG_HYBRID_CANDIDATE_MULTIPLIER", "2")
    monkeypatch.setenv("RAG_HYBRID_MIN_CANDIDATE_K", "10")
    monkeypatch.setenv("RAG_DEDUP_SIMILARITY_THRESHOLD", "0.8")

    config = RagConfig.from_env()

    assert config.bm25_k1 == 1.2
    assert config.bm25_b == 0.5
    assert config.rrf_k == 30
    assert config.hybrid_candidate_multiplier == 2
    assert config.hybrid_min_candidate_k == 10
    assert config.dedup_similarity_threshold == 0.8


def test_from_env_falls_back_to_defaults_when_unset(monkeypatch):
    for var in (
        "RAG_CHUNK_SIZE",
        "RAG_CHUNK_OVERLAP",
        "RAG_CHUNKING_STRATEGY",
        "RAG_TOP_K",
        "RAG_SCORE_THRESHOLD",
        "RAG_EMBEDDING_PROVIDER",
        "EMBEDDING_MODEL",
        "OPENAI_API_KEY",
        "RAG_BM25_K1",
        "RAG_BM25_B",
        "RAG_RRF_K",
        "RAG_HYBRID_CANDIDATE_MULTIPLIER",
        "RAG_HYBRID_MIN_CANDIDATE_K",
        "RAG_DEDUP_SIMILARITY_THRESHOLD",
    ):
        monkeypatch.delenv(var, raising=False)

    config = RagConfig.from_env()
    assert config == RagConfig()
