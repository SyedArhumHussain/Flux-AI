# RAG Development Guide

Implementation guidance for `src/voice_rag/rag/`. Read `CLAUDE.md` rules 2
and 4 first (RAG is the focus; no fabricated information) — they're
non-negotiable constraints this guide operates within.

## Phase 1 (RAG Foundation) — implemented

A standalone, dense-only RAG pipeline is implemented and tested,
independent of LiveKit/FastAPI/LangGraph. See
`docs/adr/0001-standalone-rag-foundation.md` for why it's sequenced ahead
of the voice loop and why hybrid is deliberately deferred (the logged gap
`CLAUDE.md` rule 2 requires).

```python
from voice_rag.rag import RagPipeline

pipeline = RagPipeline()                      # local embeddings, local store
pipeline.ingest(["docs/a.md", "docs/b.txt"])   # parse -> chunk -> embed -> index
results = pipeline.retrieve("how does X work?", top_k=5)
for r in results:
    print(r.score, r.source, r.text)
```

Modules, each independently unit-tested (`tests/unit/rag/`):

| Module | Responsibility |
|---|---|
| `parsing.py` | `.txt`/`.md`/`.html` (stdlib) + `.pdf` (`pypdf`, lazy) → `Document` |
| `chunking.py` | `FixedSizeChunker` (sliding window + overlap) and `StructuralChunker` (heading-aware, falls back to fixed-size) |
| `embeddings.py` | `EmbeddingProvider` protocol; `LocalHashingEmbeddingProvider` (default, offline, deterministic) and `OpenAIEmbeddingProvider` (real, lazy-imported) |
| `vector_store.py` | `LocalVectorStore` — brute-force cosine search, JSONL persistence |
| `dense_retriever.py` | `DenseRetriever` — basic (non-hybrid) dense retrieval, sync + async |
| `config.py` | `RagConfig` — chunk size/overlap/strategy, embedding provider, `top_k`, `score_threshold` |
| `pipeline.py` | `RagPipeline` — the ingest/retrieve/save/load facade above |

`rag/retriever.py` (the `Retriever` Protocol `agents/graph.py` will call)
is untouched — it's the reserved Phase 2 seam. Nothing above imports it or
`voice_rag.agents`.

Known limitations to resolve in Phase 2 (see the ADR for numbers):
`LocalVectorStore`'s brute-force search stays inside the 110ms retrieval
budget only up to roughly 100–150 chunks at the default local-embedding
dimension — real scale needs Qdrant. `LocalHashingEmbeddingProvider` is a
deterministic offline stand-in for tests/dev, not a quality bar for real
relevance — use `OpenAIEmbeddingProvider` (or whatever Phase 2 settles on)
to judge actual retrieval quality.

## Phase 2 (Hybrid RAG) — implemented (standalone)

BM25 sparse retrieval and RRF fusion are implemented and evaluated,
still as a standalone addition to `rag/` (not yet wired into
`rag/retriever.py`/`agents/graph.py`). See
`docs/adr/0002-hybrid-rrf-retrieval.md` for the design and, importantly,
the honest evaluation: **mixed results at top_k=5, a clear win at
top_k=3, on a small foundation-scale eval corpus** — not an unconditional
"hybrid is better."

```python
pipeline.retrieve("q")                          # dense only (unchanged)
pipeline.retrieve_sparse("q")                    # BM25 only
pipeline.retrieve_hybrid("q")                    # dense + sparse, RRF-fused
await pipeline.aretrieve_hybrid("q")             # same, concurrent (asyncio.gather)
pipeline.retrieve_hybrid("q", metadata_filter={"source": "docs/a.md"})
```

New modules: `tokenize.py` (tokenizer shared by dense hashing + BM25,
promoted out of `embeddings.py`), `sparse_retriever.py` (`BM25Index`,
`SparseRetriever` — pure Python, no `rank-bm25` dependency),
`filtering.py` (`matches_filter`, shared by dense and sparse search),
`hybrid_retriever.py` (`reciprocal_rank_fusion`, `deduplicate`,
`HybridRetriever`). `scripts/evaluate_retrieval.py` measures Hit Rate@k,
MRR@k, and latency for all three methods against
`tests/fixtures/rag_eval/` (12 docs, 24 labeled queries).

**Measured, not assumed**: at this CPU-bound, in-process scale, the
required `asyncio.gather` concurrent path is currently *slower* than
sequential (thread-dispatch overhead exceeds what two CPU-bound Python
threads can actually overlap) — see the ADR. Expected to reverse once
either retriever does real I/O (a remote vector DB, `OpenAIEmbeddingProvider`'s
network call); not yet verified.

## Why hybrid, not dense-only

Voice queries are short, colloquial, and frequently contain exact terms —
product names, IDs, proper nouns — that get lost in dense/embedding
similarity but are trivially matched by keyword/sparse search. Dense
search alone under-retrieves precise terms; sparse search alone misses
paraphrase and semantic similarity. Hybrid retrieval fuses both:

```
final_score = alpha * dense_score + (1 - alpha) * sparse_score
```

`RAG_HYBRID_ALPHA` (`.env`, default 0.5) controls the blend. Tune it with
real query logs once available — don't guess a "best" value up front.

**Implementation note**: the standalone hybrid layer
(`rag/hybrid_retriever.py`) fuses with Reciprocal Rank Fusion instead of
this alpha-weighted blend — cosine similarity and BM25 scores aren't on a
comparable scale, and RRF only needs rank order, sidestepping
normalization entirely. See `docs/adr/0002-hybrid-rrf-retrieval.md` for
the full reasoning. `RAG_HYBRID_ALPHA` remains unimplemented; reconcile
this if/when `rag/retriever.py` adopts one approach or the other.

## Target implementation (Phase 2)

1. **Ingestion** (`rag/ingestion.py`) — dense half done (Phase 1, above)
   - Chunking: prefer semantic/structural chunking (headings, paragraphs)
     over fixed-size windows where source documents have structure ✅
     (`chunking.py:StructuralChunker`). Keep chunks small enough for
     precise retrieval but large enough to be self-contained (rule of
     thumb: 200–500 tokens; validate against real content — default is
     400/50 overlap, both configurable via `RagConfig`).
   - Every chunk stores enough metadata to populate
     `RetrievedChunk.source` unambiguously (document id/title + location) ✅.
   - Embed with `EMBEDDING_MODEL` (`.env`) ✅ (`OpenAIEmbeddingProvider`)
     and index into the vector DB (`VECTOR_DB_PROVIDER`, default Qdrant) —
     **still open**: Phase 1 indexes into `LocalVectorStore`, not Qdrant.
     Build/update the sparse (BM25) index over the same chunk set — **still
     open** — so dense and sparse indices never drift out of sync with
     each other. `RagPipeline.ingest()` now feeds both `LocalVectorStore`
     and `BM25Index` from the same chunk list ✅ — the "still open" part
     is only the Qdrant swap, not the sparse/dense sync concern.

2. **Retrieval** (`rag/retriever.py`) — dense+sparse+fusion+reranking done
   standalone (Phase 2/3, above); wiring into this Protocol is done too
   ✅ (ADR 0004) — `RagRetriever` implements it via
   `RagPipeline.aretrieve_reranked()`.
   - Implement `Retriever.retrieve(query, top_k)` satisfying the
     `Protocol` already defined — this keeps `agents/graph.py` decoupled
     from the specific vector DB/search implementation. Reuse
     `rag/hybrid_retriever.py:HybridRetriever` (composing
     `DenseRetriever`/`SparseRetriever`) rather than reimplementing fusion
     here ✅ — swap `LocalVectorStore` for the Qdrant-backed store inside
     `DenseRetriever` when that lands, everything above it (including
     `RagRetriever`) is unaffected.
   - Run dense and sparse search concurrently (`asyncio.gather`) ✅
     (`HybridRetriever.aretrieve`) — **measured**, not just implemented:
     at foundation scale this is currently *slower* than sequential (CPU-
     bound work, thread-dispatch overhead) — see the ADR before assuming
     it's a latency win once wired in.
   - Fuse with RRF, not `RAG_HYBRID_ALPHA` ✅ (see "Why hybrid" above) —
     return top `RAG_TOP_K` (`.env`, default 8).
   - Every returned `RetrievedChunk` must include `source` and `score` —
     never fabricate or omit either. If a chunk's source can't be
     determined, drop the chunk rather than return it with a placeholder
     source. ✅
   - Stay inside the 110ms retrieval budget (trimmed from 120ms — docs/adr/0006-fast-router.md) (`configs/latency_budgets.yaml`) ✅
     at foundation scale (see the ADR's latency table) — re-verify once
     backed by Qdrant instead of `LocalVectorStore`.
     If dense+sparse+fusion can't fit, profile before adding
     reranking — reranking is a Phase 3 addition and must justify its own
     latency cost or run off the critical path. **Added** (Phase 3,
     pulled forward standalone, same as hybrid was for Phase 2): a
     lexical (non-LLM, non-cross-encoder) second-stage rescoring pass —
     `rag/reranker.py`, `RagPipeline.retrieve_reranked()` — chosen and
     kept specifically because it fit this rule (measured ~0.5ms p50
     overhead over hybrid, 0/200 budget breaches) without a new
     dependency. See `docs/adr/0003-lexical-reranking.md`.

3. **Grounding contract into generation**
   - `generate_node` (and `llm/streaming.py`) must only ever be given
     `retrieved_chunks` as source-of-truth context — do not let the LLM
     fall back to parametric knowledge when chunks are empty; instead the
     graph should produce an explicit "I don't know / let me find out"
     response. See `CLAUDE.md` rule 4.

## What "done" looks like for Phase 2

- ~~`NotImplementedRetriever` replaced by a real hybrid implementation
  passing the `Retriever` protocol.~~ ✅ `rag/retriever.py:RagRetriever`
  (hybrid + lexical reranking, via `RagPipeline.aretrieve_reranked()`)
  passes the `Retriever` protocol and is what `retrieve_node` calls
  through `get_retriever()`. `NotImplementedRetriever` is kept only as an
  explicit placeholder for tests/manual use — see
  `docs/adr/0004-wiring-retrieval-into-the-graph.md`.
- ~~`tests/integration` covers retrieval~~ ✅ dense/sparse/hybrid, against
  the local store — against a real/containerized vector DB (Qdrant) is
  still open.
- Retrieval latency benchmarked and logged against the 110ms budget (trimmed from 120ms to make room for the Fast Router — docs/adr/0006-fast-router.md) ✅
  (`scripts/evaluate_retrieval.py`, `docs/adr/0002-hybrid-rrf-retrieval.md`)
  — and now measured end-to-end through the compiled graph too (ADR 0004:
  35.5ms p50, 0/200 breaches at 34-chunk scale).
- No path in the codebase lets `generate_node` produce a claim without a
  corresponding `RetrievedChunk.source` — still true, though now for a
  more direct reason: `retrieve_node` populates real, source-attributed
  `retrieved_chunks` (ADR 0004), but `generate_node` still doesn't
  generate any text from them yet (Phase 1 stub) — there's no claim to
  check yet, not just no wiring.

## Anti-patterns to avoid

- Silently widening `RAG_TOP_K` or lowering score thresholds to "get more
  hits" — this increases hallucination surface without improving
  accuracy; fix retrieval quality instead (better chunking, better
  embeddings, query rewriting).
- Reranking on the hot path without a latency budget for it.
- Chunking strategies that split a fact across chunks such that no single
  chunk is independently citable.
