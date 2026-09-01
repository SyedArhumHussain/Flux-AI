# 0001. Standalone RAG Foundation: dense-only, framework-independent, ahead of Phase 1 voice loop

Date: 2026-08-20
Status: accepted

## Context

`ROADMAP.md` sequences work as Phase 1 = core voice loop (no RAG), Phase 2
= Hybrid RAG wired into `agents/graph.py`. This work was requested as
"Phase 1: RAG Foundation" — a different framing: build and validate the
RAG pipeline as a standalone, independently testable component *before*
either the voice loop or the LangGraph wiring exists, so retrieval
correctness and latency are established on their own, not confounded with
STT/LLM/TTS integration.

This deliberately touches two things `CLAUDE.md`/`ROADMAP.md` treat as
settled:

1. **Sequencing**: building RAG ahead of the Phase 1 voice loop, rather
   than after it (Phase 2 in the current `ROADMAP.md` numbering).
2. **Hybrid retrieval**: `CLAUDE.md` rule 2 says hybrid (dense+sparse) is
   a hard requirement, "not implemented ahead of the roadmap without
   checking in first," and dropping to dense-only must be "explicit" and
   "logged as a known gap" if done at all.

## Decision

- Build `src/voice_rag/rag/{types,parsing,chunking,embeddings,vector_store,
  dense_retriever,config,pipeline,ingestion}.py` as a **standalone package**:
  no import of `voice_rag.agents`, `fastapi`, or `langgraph` anywhere in
  it. It has its own `RagConfig` (not `voice_rag.config.Settings`) and its
  own `RetrievedChunk` type (shaped to match
  `voice_rag.agents.state.RetrievedChunk` for a trivial future adapter,
  via `RetrievedChunk.to_state_chunk()`, but not importing it).
- **Dense retrieval only.** This is the explicit, logged gap `CLAUDE.md`
  rule 2 requires: sparse (BM25) retrieval and dense+sparse fusion
  (`RAG_HYBRID_ALPHA`) are not implemented. `src/voice_rag/rag/retriever.py`
  (the `Retriever` Protocol + `NotImplementedRetriever` that
  `agents/graph.py`'s `retrieve_node` will eventually call) is left
  **untouched** — it remains the reserved Phase 2 integration seam. The
  new `DenseRetriever` in `dense_retriever.py` is a separate class this
  phase's tests exercise directly; it is not wired into `retriever.py` or
  `graph.py`.
- **Local vector storage, not Qdrant.** `LocalVectorStore` is an
  in-memory, brute-force cosine-similarity store with JSONL persistence.
  `Settings.vector_db_provider` (Qdrant/Pinecone/pgvector) is unaffected
  and remains the target for Phase 2 at production scale.
- **Local, dependency-free embeddings by default.** `LocalHashingEmbeddingProvider`
  (feature hashing + L2 normalization, no ML model, no network) is the
  default embedder and the only one `tests/unit` may use, per `AGENTS.md`
  ("unit tests stay network-free"). `OpenAIEmbeddingProvider` (real
  semantic embeddings, matching `Settings.embedding_model`) is available
  and lazily imported, exercised only in a `tests/integration` test
  skipped without `OPENAI_API_KEY`.
- `ROADMAP.md`'s Phase 2 checklist is updated to check off the items this
  phase actually delivers (ingestion pipeline, dense retrieval,
  source-attributed chunks, retrieval latency measurement) while leaving
  sparse retrieval/fusion and the `AgentState` wiring unchecked — phase
  *numbering* is left alone; only completed-item bookkeeping changes.

## Consequences

**Easier:**
- RAG correctness, chunking quality, and retrieval latency are testable
  today, in isolation, without a LiveKit room, a running FastAPI process,
  or a compiled LangGraph graph — fast, deterministic CI.
- The Phase 2 integration surface is small and well-defined: implement
  sparse search + fusion in `rag/retriever.py`, calling into
  `DenseRetriever`/`RagPipeline` for the dense half, and adapt
  `RetrievedChunk` via `.to_state_chunk()`.

**Harder / deferred:**
- **No hybrid retrieval yet.** Voice queries with exact terms (IDs, names)
  that dense-only under-retrieves are not yet handled — this is the
  logged gap `CLAUDE.md` requires calling out. Do not treat this pipeline
  as "done" for the product's grounding requirements until sparse fusion
  lands.
- **`LocalVectorStore` does not scale past foundation size.** Brute-force
  cosine over pure-Python float lists is O(n·d) per query. Measured on
  this machine (`scripts/benchmark_rag.py`, synthetic fixed-size chunks,
  `top_k=8`):

  | chunks | dim=256 | dim=1024 | dim=4096 (default) |
  |---:|---:|---:|---:|
  | 200  | 6ms   | 23ms  | 93ms  |
  | 1000 | 30ms  | 118ms | 477ms |

  Against the 120ms retrieval budget in `configs/latency_budgets.yaml`,
  the default (dim=4096, chosen for hashing-collision quality at small
  scale — see below) stays in budget only up to roughly 100–150 chunks.
  This store is not the Phase 2 answer for a real knowledge base; Qdrant
  (already anticipated in `Settings.vector_db_provider`) is.
- **`LocalHashingEmbeddingProvider` is not a semantic embedder.** It is a
  deterministic bag-of-words-style hash (unigrams + bigrams, stopword
  filtered, L2-normalized) chosen specifically so unit tests need no
  network/model. Ranking quality is noticeably weaker than a real
  embedding model, especially at low dimension (256-dim produced visible
  hash-collision noise in manual spot checks — e.g. an unrelated
  chunk outscoring the correct one on a literal-keyword query); the
  default was raised to 4096 to make that acceptably rare for
  foundation-scale corpora (a handful of documents), at the cost of the
  scaling numbers above. Real relevance quality should be evaluated with
  `OpenAIEmbeddingProvider` (or whatever Phase 2 settles on), not this
  provider.
- Anyone continuing into the voice-loop/LangGraph phases should not assume
  `rag/retriever.py`'s stub has changed — it hasn't; `retrieve_node` in
  `agents/graph.py` still returns no chunks until Phase 2 wiring happens.
