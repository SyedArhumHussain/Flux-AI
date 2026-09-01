import math

import pytest

from voice_rag.rag.embeddings import LocalHashingEmbeddingProvider, OpenAIEmbeddingProvider


def _norm(vector: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vector))


def test_local_embedder_dimension_matches_config():
    embedder = LocalHashingEmbeddingProvider(dimension=64)
    vector = embedder.embed_query("hello world")
    assert len(vector) == 64
    assert embedder.dimension == 64


def test_local_embedder_is_deterministic():
    embedder = LocalHashingEmbeddingProvider(dimension=128)
    first = embedder.embed_query("the retrieval budget is 120ms")
    second = LocalHashingEmbeddingProvider(dimension=128).embed_query(
        "the retrieval budget is 120ms"
    )
    assert first == second


def test_local_embedder_vectors_are_unit_normalized():
    embedder = LocalHashingEmbeddingProvider(dimension=128)
    vector = embedder.embed_query("dense and sparse retrieval fusion")
    assert math.isclose(_norm(vector), 1.0, rel_tol=1e-6)


def test_local_embedder_empty_text_returns_zero_vector():
    embedder = LocalHashingEmbeddingProvider(dimension=32)
    vector = embedder.embed_query("   ")
    assert vector == [0.0] * 32


def test_local_embedder_batch_matches_single(monkeypatch=None):
    embedder = LocalHashingEmbeddingProvider(dimension=64)
    texts = ["latency budget retrieval", "coffee brewing water temperature"]
    batch = embedder.embed_documents(texts)
    singles = [embedder.embed_query(t) for t in texts]
    assert batch == singles


def test_local_embedder_similar_texts_score_higher_than_unrelated():
    embedder = LocalHashingEmbeddingProvider(dimension=1024)
    a = embedder.embed_query("retrieval latency budget for the RAG pipeline")
    b = embedder.embed_query("the RAG retrieval budget stays inside its latency target")
    c = embedder.embed_query("brew coffee with fresh water and whole beans")

    def cosine(x, y):
        return sum(xi * yi for xi, yi in zip(x, y, strict=True))  # already unit-normalized

    assert cosine(a, b) > cosine(a, c)


def test_local_embedder_rejects_nonpositive_dimension():
    with pytest.raises(ValueError):
        LocalHashingEmbeddingProvider(dimension=0)


def test_openai_embedder_is_type_correct_without_network_call():
    # Constructing the provider must not perform any network I/O — only
    # embed_documents()/embed_query() do, and neither is called here.
    embedder = OpenAIEmbeddingProvider(model="text-embedding-3-small", api_key="unused-in-test")
    assert isinstance(embedder, OpenAIEmbeddingProvider)
    assert embedder.dimension == 1536
    assert embedder.model == "text-embedding-3-small"
