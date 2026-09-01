import pytest

from voice_rag.rag.chunking import ChunkingStrategy, chunk_document
from voice_rag.rag.config import RagConfig
from voice_rag.rag.dense_retriever import DenseRetriever
from voice_rag.rag.embeddings import LocalHashingEmbeddingProvider
from voice_rag.rag.parsing import parse_documents
from voice_rag.rag.vector_store import LocalVectorStore


@pytest.fixture
def retriever(sample_doc_paths) -> DenseRetriever:
    config = RagConfig(chunking_strategy=ChunkingStrategy.STRUCTURAL, top_k=8)
    embedder = LocalHashingEmbeddingProvider(dimension=config.embedding_dimension)
    store = LocalVectorStore()

    documents, skipped = parse_documents(sample_doc_paths)
    assert skipped == []
    chunks = [
        c
        for doc in documents
        for c in chunk_document(
            doc,
            strategy=config.chunking_strategy,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
    ]
    store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    return DenseRetriever(store, embedder, config)


def test_retrieve_returns_requested_top_k(retriever: DenseRetriever):
    results = retriever.retrieve("latency budget", top_k=2)
    assert len(results) == 2


def test_retrieve_every_result_has_a_source(retriever: DenseRetriever):
    for result in retriever.retrieve("hybrid retrieval fusion", top_k=5):
        assert result.source
        assert result.method == "dense"


def test_retrieve_relevant_doc_beats_irrelevant_doc(retriever: DenseRetriever):
    # top_k = every chunk in the store, so nothing is cut off by ranking.
    total_chunks = len(retriever.store)
    results = retriever.retrieve(
        "Why does the RAG pipeline fuse dense and sparse scores?", top_k=total_chunks
    )
    scores_by_source: dict[str, float] = {}
    for r in results:
        scores_by_source[r.source] = max(scores_by_source.get(r.source, 0.0), r.score)

    hybrid_score = next(v for k, v in scores_by_source.items() if "hybrid_rag" in k)
    coffee_score = scores_by_source.get(next(k for k in scores_by_source if "coffee" in k), 0.0)
    assert hybrid_score > coffee_score


def test_retrieve_coffee_query_ranks_coffee_doc_first(retriever: DenseRetriever):
    results = retriever.retrieve("What water temperature should I use to brew coffee?", top_k=1)
    assert len(results) == 1
    assert "coffee" in results[0].source


def test_retrieve_empty_query_returns_no_results(retriever: DenseRetriever):
    assert retriever.retrieve("   ") == []


def test_retrieve_score_threshold_filters_results(retriever: DenseRetriever):
    all_results = retriever.retrieve("coffee", top_k=8, score_threshold=0.0)
    filtered = retriever.retrieve("coffee", top_k=8, score_threshold=0.99)
    assert len(filtered) <= len(all_results)


@pytest.mark.asyncio
async def test_aretrieve_matches_sync_retrieve(retriever: DenseRetriever):
    sync_results = retriever.retrieve("latency budget", top_k=3)
    async_results = await retriever.aretrieve("latency budget", top_k=3)
    assert [r.chunk_id for r in sync_results] == [r.chunk_id for r in async_results]
