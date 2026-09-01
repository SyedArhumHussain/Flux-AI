"""Labeled evaluation queries for the RAG retrieval eval corpus
(`tests/fixtures/rag_eval/`, 12 documents, one topic each).

Each entry maps a query to the source document(s) that answer it
(document-level relevance — "any chunk from this file counts as a hit").
`category` splits queries into two kinds, matching the architecture's own
stated rationale for hybrid retrieval
(`docs/development/rag_development.md`):

- `"keyword"`: reuses an exact term/identifier from the source document
  (env var names, model names, endpoint paths) — the case sparse/BM25 is
  supposed to be strong at and dense is supposed to sometimes miss.
- `"semantic"`: paraphrases the document's content without reusing its
  distinctive vocabulary — the case dense embeddings are supposed to be
  strong at and BM25 cannot match at all.

`scripts/evaluate_retrieval.py` reports Hit Rate/MRR overall and broken
down by category, so the eval can show — honestly — where each method
wins or loses, not just an aggregate.
"""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

EVAL_CORPUS_DIR = Path(__file__).resolve().parent


class EvalQuery(TypedDict):
    query: str
    relevant_sources: list[str]  # filenames, relative to EVAL_CORPUS_DIR
    category: str  # "keyword" | "semantic"


EVAL_QUERIES: list[EvalQuery] = [
    # -- deepgram_stt.md --
    {
        "query": "What does DEEPGRAM_MODEL default to?",
        "relevant_sources": ["deepgram_stt.md"],
        "category": "keyword",
    },
    {
        "query": (
            "How does the system convert what the caller "
            "is saying into text while they're still talking?"
        ),
        "relevant_sources": ["deepgram_stt.md"],
        "category": "semantic",
    },
    # -- cartesia_tts.md --
    {
        "query": "What is the default value of CARTESIA_MODEL?",
        "relevant_sources": ["cartesia_tts.md"],
        "category": "keyword",
    },
    {
        "query": (
            "How does the agent start speaking its answer "
            "without waiting for the whole reply to finish generating?"
        ),
        "relevant_sources": ["cartesia_tts.md"],
        "category": "semantic",
    },
    # -- langgraph_orchestration.md --
    {
        "query": "What fields does AgentState hold?",
        "relevant_sources": ["langgraph_orchestration.md"],
        "category": "keyword",
    },
    {
        "query": (
            "Why is a conversation turn modeled as a "
            "graph invocation instead of an ordinary function call?"
        ),
        "relevant_sources": ["langgraph_orchestration.md"],
        "category": "semantic",
    },
    # -- grounding_policy.md --
    {
        "query": "When is the grounded flag allowed to be set to true?",
        "relevant_sources": ["grounding_policy.md"],
        "category": "keyword",
    },
    {
        "query": (
            "What should the assistant do if it doesn't "
            "actually know the answer instead of making something up?"
        ),
        "relevant_sources": ["grounding_policy.md"],
        "category": "semantic",
    },
    # -- chunking_strategies.md --
    {
        "query": "What is the recommended token range for a chunk?",
        "relevant_sources": ["chunking_strategies.md"],
        "category": "keyword",
    },
    {
        "query": (
            "What's a better way to split a document into "
            "pieces than cutting it every fixed number of words?"
        ),
        "relevant_sources": ["chunking_strategies.md"],
        "category": "semantic",
    },
    # -- embeddings_and_vectors.md --
    {
        "query": "What is the default value of EMBEDDING_MODEL?",
        "relevant_sources": ["embeddings_and_vectors.md"],
        "category": "keyword",
    },
    {
        "query": (
            "How can a search system find a passage with "
            "the same meaning as a question but completely different words?"
        ),
        "relevant_sources": ["embeddings_and_vectors.md"],
        "category": "semantic",
    },
    # -- bm25_sparse_search.md --
    {
        "query": "How does BM25 penalize long chunks compared to short ones?",
        "relevant_sources": ["bm25_sparse_search.md"],
        "category": "keyword",
    },
    {
        "query": (
            "Why is keyword search sometimes better than "
            "semantic search for finding an exact product name?"
        ),
        "relevant_sources": ["bm25_sparse_search.md"],
        "category": "semantic",
    },
    # -- fastapi_api_layer.md --
    {
        "query": "What does the /ready endpoint check?",
        "relevant_sources": ["fastapi_api_layer.md"],
        "category": "keyword",
    },
    {
        "query": "Where do HTTP concerns like health checks belong in this system?",
        "relevant_sources": ["fastapi_api_layer.md"],
        "category": "semantic",
    },
    # -- latency_budgets.md --
    {
        "query": "What is the retrieval budget in milliseconds?",
        "relevant_sources": ["latency_budgets.md"],
        "category": "keyword",
    },
    {
        "query": (
            "What is the target time for the caller "
            "to start hearing a reply after they stop talking?"
        ),
        "relevant_sources": ["latency_budgets.md"],
        "category": "semantic",
    },
    # -- hybrid_rag.md --
    {
        "query": "What is the formula for combining dense and sparse retrieval scores?",
        "relevant_sources": ["hybrid_rag.md"],
        "category": "keyword",
    },
    {
        "query": (
            "Why doesn't relying only on semantic embedding "
            "search work well for short spoken queries?"
        ),
        "relevant_sources": ["hybrid_rag.md"],
        "category": "semantic",
    },
    # -- livekit_transport.md --
    {
        "query": "What happens to in-flight audio when the caller interrupts the agent?",
        "relevant_sources": ["livekit_transport.md"],
        "category": "keyword",
    },
    {
        "query": (
            "How does the system know when someone starts talking over the assistant mid-reply?"
        ),
        "relevant_sources": ["livekit_transport.md"],
        "category": "semantic",
    },
    # -- coffee.txt (topical distractor, also its own positive control) --
    {
        "query": "What water temperature range should I use for brewing coffee?",
        "relevant_sources": ["coffee.txt"],
        "category": "keyword",
    },
    {
        "query": "How long should the grounds sit before the full pour to improve extraction?",
        "relevant_sources": ["coffee.txt"],
        "category": "semantic",
    },
]
