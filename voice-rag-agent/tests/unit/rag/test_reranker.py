import pytest

from voice_rag.rag.config import RagConfig
from voice_rag.rag.dense_retriever import DenseRetriever
from voice_rag.rag.embeddings import LocalHashingEmbeddingProvider
from voice_rag.rag.hybrid_retriever import HybridRetriever
from voice_rag.rag.reranker import RerankingRetriever, lexical_score, rerank
from voice_rag.rag.sparse_retriever import BM25Index, SparseRetriever
from voice_rag.rag.tokenize import tokenize
from voice_rag.rag.types import RetrievedChunk
from voice_rag.rag.vector_store import LocalVectorStore


def _rc(
    chunk_id: str,
    text: str = "text",
    score: float = 1.0,
    source: str = "doc.md",
    heading_path: list[str] | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        source=source,
        score=score,
        chunk_id=chunk_id,
        metadata={"heading_path": heading_path or []},
    )


# -- lexical_score --


def test_lexical_score_rewards_full_query_coverage_over_partial():
    query_tokens = tokenize("deepgram model default")
    full = _rc("a", text="the DEEPGRAM_MODEL setting defaults to nova-3 by default")
    partial = _rc("b", text="deepgram handles streaming transcription")
    assert lexical_score(query_tokens, full) > lexical_score(query_tokens, partial)


def test_lexical_score_heading_match_adds_on_top_of_body_coverage():
    query_tokens = tokenize("retrieval budget")
    body_only = _rc("a", text="the retrieval budget is discussed here in passing")
    body_and_heading = _rc(
        "b",
        text="the retrieval budget is discussed here in passing",
        heading_path=["Retrieval Budget"],
    )
    assert lexical_score(query_tokens, body_only) > 0.0
    # Same body coverage (and phrase bonus), plus a heading match, must
    # score strictly higher.
    assert lexical_score(query_tokens, body_and_heading) > lexical_score(query_tokens, body_only)


def test_lexical_score_heading_only_match_still_scores_above_no_match():
    query_tokens = tokenize("retrieval budget")
    heading_only = _rc(
        "a", text="completely unrelated filler content", heading_path=["Retrieval Budget"]
    )
    no_match = _rc("b", text="completely unrelated filler content", heading_path=[])
    assert lexical_score(query_tokens, no_match) == 0.0
    assert lexical_score(query_tokens, heading_only) > 0.0


def test_lexical_score_phrase_bonus_rewards_verbatim_match():
    query_tokens = tokenize("time to first token")
    verbatim = _rc("a", text="streaming generation reports time to first token as ttft")
    scattered = _rc("b", text="first the token stream began, and only later did time get measured")
    # verbatim contains the exact token subsequence in order; scattered has
    # the same bag of tokens (full coverage) but not contiguously/in order.
    assert lexical_score(query_tokens, verbatim) > lexical_score(query_tokens, scattered)


def test_lexical_score_empty_query_is_zero():
    assert lexical_score([], _rc("a", text="anything")) == 0.0


def test_lexical_score_no_overlap_is_zero():
    query_tokens = tokenize("coffee brewing temperature")
    assert lexical_score(query_tokens, _rc("a", text="livekit handles audio transport")) == 0.0


# -- rerank (pure function) --


def test_rerank_no_lexical_signal_preserves_original_order():
    """Semantic-style queries with zero lexical overlap anywhere in the
    pool must not have their order disturbed — the reranker should have
    no opinion when it has no signal (see reranker.py module docstring)."""
    candidates = [
        _rc("a", text="zzz completely unrelated to the query", score=0.9),
        _rc("b", text="yyy also completely unrelated", score=0.5),
    ]
    result = rerank("nonexistent unmatched vocabulary", candidates, top_k=2, weight=0.5)
    assert [c.chunk_id for c in result] == ["a", "b"]


def test_rerank_lexical_signal_can_promote_a_lower_ranked_candidate():
    # "b" ranks second by original score but has full query coverage +
    # a heading match; "a" ranks first but shares no vocabulary with the
    # query at all.
    candidates = [
        _rc("a", text="unrelated filler content with no overlap", score=0.9),
        _rc(
            "b",
            text="the DEEPGRAM_MODEL setting controls which streaming model is used",
            score=0.5,
            heading_path=["Deepgram Model"],
        ),
    ]
    result = rerank("What does DEEPGRAM_MODEL default to?", candidates, top_k=2, weight=0.8)
    assert result[0].chunk_id == "b"


def test_rerank_weight_zero_is_a_no_op_on_order():
    candidates = [
        _rc("a", text="deepgram model default nova", score=0.4),
        _rc("b", text="completely unrelated", score=0.9),
    ]
    result = rerank("deepgram model default", candidates, top_k=2, weight=0.0)
    assert [c.chunk_id for c in result] == ["b", "a"]  # original score order preserved


def test_rerank_truncates_to_top_k():
    candidates = [_rc(str(i), score=float(i)) for i in range(10)]
    assert len(rerank("query text", candidates, top_k=3)) == 3


def test_rerank_empty_candidates_returns_empty():
    assert rerank("anything", [], top_k=5) == []


def test_rerank_empty_query_returns_candidates_unchanged_up_to_top_k():
    candidates = [_rc("a"), _rc("b"), _rc("c")]
    assert [c.chunk_id for c in rerank("   ", candidates, top_k=2)] == ["a", "b"]


def test_rerank_preserves_source_and_annotates_metadata():
    candidates = [_rc("a", text="deepgram model default", score=0.5, source="deepgram_stt.md")]
    result = rerank("deepgram model default", candidates, top_k=1)
    assert result[0].source == "deepgram_stt.md"
    assert result[0].metadata["reranked"] is True
    assert result[0].metadata["pre_rerank_score"] == 0.5
    assert "lexical_score" in result[0].metadata


def test_rerank_is_deterministic():
    candidates = [_rc("a", score=0.5), _rc("b", score=0.5)]
    first = rerank("query", candidates, top_k=2)
    second = rerank("query", candidates, top_k=2)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]


# -- RerankingRetriever (composed over HybridRetriever) --


@pytest.fixture
def hybrid(sample_doc_paths) -> HybridRetriever:
    config = RagConfig(top_k=8)
    embedder = LocalHashingEmbeddingProvider(dimension=config.embedding_dimension)
    store = LocalVectorStore()
    sparse_index = BM25Index()

    from voice_rag.rag.chunking import chunk_document
    from voice_rag.rag.parsing import parse_documents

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
    sparse_index.add(chunks)

    dense = DenseRetriever(store, embedder, config)
    sparse = SparseRetriever(sparse_index, config)
    return HybridRetriever(dense, sparse, config)


@pytest.fixture
def reranking(hybrid: HybridRetriever) -> RerankingRetriever:
    return RerankingRetriever(hybrid, hybrid.config)


def test_reranking_retrieve_every_result_has_a_source(reranking: RerankingRetriever):
    for r in reranking.retrieve("What water temperature should I use to brew coffee?", top_k=5):
        assert r.source


def test_reranking_retrieve_respects_top_k(reranking: RerankingRetriever):
    assert len(reranking.retrieve("latency budget retrieval", top_k=2)) == 2


def test_reranking_retrieve_empty_query_returns_no_results(reranking: RerankingRetriever):
    assert reranking.retrieve("   ") == []


def test_reranking_pool_is_at_least_rerank_pool_size(hybrid: HybridRetriever):
    """The base retriever must be asked for a pool >= rerank_pool_size,
    not just top_k, so reranking has more than top_k candidates to
    reorder."""
    config = RagConfig(top_k=8, rerank_pool_size=6)
    retriever = RerankingRetriever(hybrid, config)
    seen_top_k = []
    original_retrieve = hybrid.retrieve

    def spy(*args, **kwargs):
        seen_top_k.append(kwargs.get("top_k"))
        return original_retrieve(*args, **kwargs)

    hybrid.retrieve = spy
    try:
        retriever.retrieve("latency budget", top_k=2)
    finally:
        hybrid.retrieve = original_retrieve
    assert seen_top_k == [6]  # max(top_k=2, rerank_pool_size=6)


@pytest.mark.asyncio
async def test_reranking_aretrieve_matches_sync_retrieve_result_set(reranking: RerankingRetriever):
    sync_ids = {r.chunk_id for r in reranking.retrieve("hybrid retrieval fusion", top_k=5)}
    async_ids = {r.chunk_id for r in await reranking.aretrieve("hybrid retrieval fusion", top_k=5)}
    assert sync_ids == async_ids
