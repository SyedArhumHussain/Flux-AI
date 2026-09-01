# 0004. Wiring hybrid + reranked retrieval into `agents/graph.py`

Date: 2026-08-24
Status: accepted

## Context

ADR 0001/0002/0003 built dense, hybrid (RRF), and lexical-reranked
retrieval entirely standalone (`src/voice_rag/rag/`), deliberately *not*
wired into `agents/graph.py` — `rag/retriever.py` (the `Retriever`
Protocol `retrieve_node` depends on) stayed the `NotImplementedRetriever`
placeholder throughout, the reserved integration seam each prior ADR
named as "still out of scope." `PROJECT_STATUS.md`'s "Next step" list and
`ROADMAP.md` Phase 2 both explicitly named this wiring as the next step
once reranking was evaluated and kept (ADR 0003) — this session does it.

## Decision

### `rag/retriever.py`: the seam, filled in

- `Retriever` Protocol: unchanged.
- `NotImplementedRetriever`: kept, but no longer what `graph.py` uses by
  default — repurposed as an explicit placeholder for tests/manual code
  that specifically wants the "retrieval unimplemented" path, since
  raising is more useful there than silently returning `[]`.
- `RagRetriever` (new): a thin adapter — `RagPipeline.aretrieve_reranked()`
  (dense + sparse RRF fusion, then lexical reranking — ADR 0002/0003, the
  best-evaluated method across both) then `.to_state_chunk()` per chunk to
  bridge `rag.types.RetrievedChunk` (pydantic) to `agents.state.RetrievedChunk`
  (the flat `TypedDict` `AgentState` needs, per `rag/types.py`'s own
  `to_state_chunk()` docstring, written for exactly this seam).
- `build_retriever(settings)` (new): constructs the `RagPipeline` and does
  any index load (`RagPipeline.load()`) or directory ingest
  (`RagPipeline.ingest()`) *here* — at construction time — never inside
  `retrieve_node`. That's CLAUDE.md rule 1 ("No blocking I/O on the hot
  path") applied to startup, not just per-query calls.
- `get_retriever()` (new): `@lru_cache`, mirrors `get_settings()`'s own
  process-wide caching exactly — built once per process from
  `get_settings()`. `graph.py` calls this, not `build_retriever` directly;
  tests use `build_retriever(settings)` for a fresh instance without
  touching the cache, and `get_retriever.cache_clear()` when they do need
  to force a rebuild (same pattern `get_settings.cache_clear()` already
  established).

### `Settings`: two new fields, the graph-integration config surface

`rag_index_path` (env `RAG_INDEX_PATH`) loads a previously
`RagPipeline.save()`d store; `rag_docs_dir` (env `RAG_DOCS_DIR`) ingests a
directory at startup instead. At most one should be set — `rag_index_path`
takes precedence if both are, since loading a persisted store is
unambiguous where ingesting on top of one loaded would silently duplicate
work. **Neither set is a valid, expected state** (the foundation-phase
default, and every existing test's environment): retrieval is simply
unconfigured, and `build_retriever` logs a warning and returns a working
retriever over an empty pipeline — `.retrieve()` returns `[]`, it doesn't
raise. Distinguishing "no docs" from "broken" mattered enough
(`docs/development/langgraph_development.md`'s "Error handling": define
degrade-gracefully behavior explicitly) to make it a first-class,
logged-not-silent state rather than an accident of an empty store.

### `retrieve_node`: real, budgeted, and fails soft

```python
tracker = LatencyTracker(budgets=settings.latency_budgets)
try:
    with tracker.measure(Stage.RETRIEVAL):
        chunks = await get_retriever().retrieve(query, top_k=settings.rag_top_k)
except Exception:
    logger.exception("retrieve_node: retrieval failed, degrading to no retrieved chunks")
```

- Budgeted and measured per CLAUDE.md rule 1/3: `LatencyTracker` against
  the `retrieval` stage's 120ms budget (`configs/latency_budgets.yaml`),
  logging a warning on breach (built into `LatencyTracker` itself,
  `_StageTimer.__exit__`) and surfacing the duration into
  `state["latency_ms"]` per `docs/development/langgraph_development.md`
  ("populate it from `LatencyTracker.results()` rather than hand-rolling
  separate timing").
- Fails soft: an exception anywhere in retrieval (a bad `RAG_INDEX_PATH`,
  an embedder error) is caught, logged, and degrades to `retrieved_chunks:
  []` — not an unhandled crash mid-turn. `generate_node` already treats
  empty `retrieved_chunks` as "say I don't know" (CLAUDE.md rule 4;
  unchanged), so this failure mode was already handled correctly on the
  generation side — `retrieve_node` just needed to not crash before
  reaching it.
- `generate_node` / `src/voice_rag/llm/` are **deliberately untouched** —
  still Phase 1 stubs. Wiring LLM generation is out of scope here; CLAUDE.md
  is explicit that `llm/` shouldn't be "helpfully" implemented ahead of the
  roadmap without a separate check-in.

## Evaluation

### Correctness: both states, both tested

- `tests/unit/test_graph.py::test_graph_compiles_and_returns_no_chunks_when_retrieval_unconfigured`
  (renamed from `..._stub_path`, same assertions): with no
  `RAG_INDEX_PATH`/`RAG_DOCS_DIR` set — the default environment, including
  every other existing test — `retrieved_chunks == []` and
  `response_is_grounded is False`. Same observable behavior as the old
  stub, now for a real reason (an empty pipeline genuinely has nothing to
  return) instead of a hardcoded stub body.
- `tests/unit/test_graph.py::test_graph_retrieves_real_chunks_when_a_docs_dir_is_configured`
  (new): with `RAG_DOCS_DIR` pointed at `tests/fixtures/rag`, a full graph
  invocation returns real, source-attributed, reranked chunks for a coffee
  question, and `response_is_grounded is True`. This is the test that
  actually proves the wiring works, not just that it degrades gracefully.
- `tests/unit/rag/test_retriever.py` (9 new tests): `RagRetriever`'s
  adapter shape, `build_retriever`'s index-path/docs-dir/neither branches
  (including index-path-takes-precedence), `get_retriever`'s caching, and
  that the adapter calls `aretrieve_reranked` specifically (not bare
  hybrid) — spied, not re-asserting rerank's own behavior (already covered
  by `tests/unit/rag/test_reranker.py`).

### Latency: measured end-to-end through the compiled graph, not estimated

200 invocations of the compiled graph, `RAG_DOCS_DIR` pointed at the
12-doc/34-chunk `tests/fixtures/rag_eval` corpus (same scale ADR
0002/0003 used), reading `state["latency_ms"]["retrieval"]` — the actual
number `LatencyTracker` records inside `retrieve_node`, not a separate
estimate:

| path | p50 | p95 | p99 | mean | breaches |
|---|---:|---:|---:|---:|---:|
| standalone sync `retrieve_reranked` (ADR 0003, `benchmark_rag.py`) | 18.1ms | 19.3ms | 21.4ms | 18.3ms | 0/200 |
| **wired async, through the graph (this ADR)** | **35.5ms** | **39.7ms** | **46.0ms** | **35.9ms** | **0/200** |

The async path is ~2x the sync one — but this is **not new latency cost
from the graph wiring itself**. Isolated by calling
`pipeline.aretrieve_reranked()` directly (no graph at all) at the same
corpus: p50 35.0ms, p95 36.9ms, mean 34.2ms — essentially identical to the
graph-wired number. The gap is entirely the `asyncio.gather` dense+sparse
concurrency tax ADR 0002 already measured and explained (thread-dispatch
overhead exceeding the benefit for CPU-bound, in-process work at this
scale) — it just wasn't previously visible *through the graph* because
nothing called it from there. `retrieve_node` must be async
(CLAUDE.md rule 1: "No blocking I/O on the hot path... a synchronous call
anywhere in `retrieve_node` → `generate_node` → TTS is a bug"), so this is
the architecturally correct choice even though it's currently the slower
option for CPU-bound local retrieval — ADR 0002 already predicted this
reverses once retrieval does real I/O (a remote Qdrant call, a real
`OPENAI_API_KEY`-backed embedder), which is unverified in this environment
either way.

**Still nowhere near the budget**: 35.5ms p50 uses ~30% of the 120ms
retrieval budget, leaving ~85ms of headroom — 0 breaches across 200 calls.

## Consequences

**Easier:**
- The graph produces real, grounded, source-attributed retrieval results
  end to end for the first time — `retrieve_node` is no longer a stub, and
  `response_is_grounded` reflects genuinely-populated `retrieved_chunks`
  rather than an always-`False` stub artifact.
- The unconfigured state (no index/docs configured) is explicit and
  logged, not an accidental side effect of an empty store — a maintainer
  turning on `RAG_DOCS_DIR`/`RAG_INDEX_PATH` for the first time gets a
  clear signal either way.
- `get_retriever()`/`get_settings()` now share one caching pattern,
  keeping the "process-wide singleton, cache-clear in tests" convention
  consistent rather than inventing a second one.

**Harder / open:**
- **The `asyncio.gather` concurrency tax (ADR 0002) is now live on the
  simulated hot path**, not just a standalone benchmark finding — 35.5ms
  p50 is well inside budget today, but this tax scales with however much
  slower thread-dispatch overhead gets relative to the real work as the
  corpus grows, and should be re-measured once `LocalVectorStore` is
  replaced by Qdrant (real I/O may flip this back in the concurrent path's
  favor, as ADR 0002 predicted, but that's still unverified).
- `generate_node`/`llm/streaming.py` remain stubs — `response_text` is
  still always `""`. This ADR only wires retrieval; a turn through the
  live graph does not yet produce a spoken answer. Don't read "grounding
  works" as "the agent answers questions" — those are different exit
  criteria (`ROADMAP.md` Phase 1/2).
- `RAG_INDEX_PATH`/`RAG_DOCS_DIR` are a foundation-phase convenience, not
  the target architecture — `Settings.vector_db_provider` (Qdrant) is
  still the intended real backend and is unaffected/unused by this change,
  per ADR 0001/0002.
- `get_retriever()`'s cache means the first call in a process pays the
  index-load/ingest cost and every subsequent call reuses it — correct for
  a long-lived server process, but tests that change `RAG_DOCS_DIR`/
  `RAG_INDEX_PATH` mid-suite must remember to call
  `get_retriever.cache_clear()` (and `get_settings.cache_clear()`), same
  as any test touching `get_settings()`'s existing cache.

## Verdict: kept

The wiring is correct (two new graph tests plus 9 new retriever tests, 155
total unit+integration tests passing), degrades gracefully when
unconfigured or on failure, and — the applicable "keep only if it fits the
latency budget" bar from ADR 0003 — measured end-to-end at 35.5ms p50
against the 120ms retrieval budget, 0/200 breaches. The concurrency tax is
a known, already-documented tradeoff (ADR 0002) now visible on the real
path rather than a new cost this change introduced.
