# ROADMAP.md

Phase plan for the Voice-RAG Agent. Phases are gated — do not start a phase
until the previous one is validated (see `PROJECT_STATUS.md`).

## Phase 0 — Foundation (current)

Goal: a clean, runnable, well-documented repository skeleton with no
advanced functionality, so every later phase has a stable base to build on.

- [x] Project structure (`src/voice_rag`, `docs/`, `tests/`, `configs/`)
- [x] Governance docs: `CLAUDE.md`, `AGENTS.md`, `ARCHITECTURE.md`,
      `ROADMAP.md`, `PROJECT_STATUS.md`, `CHANGELOG.md`
- [x] Development instruction docs for RAG / LangGraph / voice
- [x] `pyproject.toml` with core stack (FastAPI, LangGraph) + extras for
      voice/RAG providers
- [x] `.env.example` covering all planned providers and latency budgets
- [x] Minimal FastAPI app with health/readiness endpoints
- [x] LangGraph skeleton graph (`retrieve → generate`) with stub nodes
- [x] Unit test scaffold, all green
- [ ] **Validation sign-off** (this session) — see `PROJECT_STATUS.md`

**Exit criteria**: `pip install -e ".[dev]"` succeeds, `pytest` passes,
`uvicorn voice_rag.main:app` serves `/health`, directory structure and
docs reviewed.

## Phase 1 — Core voice loop (no RAG yet)

Goal: prove the real-time audio path end to end with a non-grounded
(or trivially grounded) response, so latency on the *transport + STT + LLM
+ TTS* path is measured before RAG complexity is added.

**Streaming LLM generation exists (2026-08-24)** — but not in the
isolated, non-grounded form this phase originally envisioned: RAG was
built first (same "ahead of schedule" pattern as Phase 2's retrieval —
see ADR 0001), so `llm/streaming.py:stream_response()` is *always*
grounded in `retrieved_chunks`, not validated standalone against a
hardcoded context first. See `docs/adr/0005-streaming-llm-generation.md`.
The LiveKit/Deepgram/Cartesia transport work below can reuse it as-is —
Phase 1's remaining gap is transport, not the LLM call.

**LiveKit `Agent`/`AgentSession` orchestration exists (2026-08-25,
"Phase 9" in this project's own session labeling — see Phase 9 below and
`docs/adr/0009-livekit-voice-layer.md`)** — the *transport orchestration*
half of this phase's remaining gap, not the STT/TTS provider half. A
real `Agent`/`AgentSession`, connection lifecycle, and a LangGraph
adapter (`voice_rag.voice`) all exist and are tested against real SDK
types. **Deepgram Nova-3 STT + Silero VAD now exist too (2026-08-26,
"Phase 10" — see Phase 10 below and
`docs/adr/0010-deepgram-stt-silero-vad.md`)**: real STT/VAD are wired by
default in `entrypoint.py`. **Cartesia Sonic TTS now exists too
(2026-08-26, "Phase 12" — see Phase 12 below and
`docs/adr/0012-cartesia-streaming-tts.md`)**: real TTS is wired by
default too — no unwired provider slot remains. No real LiveKit server
round-trip has been exercised (every test mocks the network boundary) —
see the checkboxes below.

- [x] LiveKit agent worker process (`voice_rag.voice.worker`/
      `entrypoint`) — **structure done, never run against a real LiveKit
      server** (`docs/adr/0009-livekit-voice-layer.md`).
- [ ] LiveKit room join, real audio in/out — orchestration exists
      (`AgentSession.start()`); untested against a real room/server —
      every test mocks this boundary (ADR 0009 "Limits").
- [x] Deepgram Nova-3 streaming STT integration (interim + final) —
      **done 2026-08-26** (`docs/adr/0010-deepgram-stt-silero-vad.md`):
      `voice/providers.py:build_stt()`, wired into `build_agent(stt=...)`
      via `entrypoint.py`; `AgentSession` handles interim/final
      internally once attached. Configuration verified against the real
      `livekit-plugins-deepgram` plugin (mocked construction + real
      `silero.VAD.load()` for the VAD half below); no real Deepgram API
      key/network round-trip exercised yet in this environment.
- [x] Silero VAD integration, tuned for low-latency turn detection —
      **done 2026-08-26** (ADR 0010): `voice/providers.py:build_vad()`,
      wired into `build_agent(vad=...)`; `VoiceConfig` gained `vad_*`
      tunables (`min_silence_duration` lowered 0.55s -> 0.35s) and
      `endpointing_min_delay_seconds` lowered 0.5s -> 0.3s, each change
      justified individually, not load-tested against real call data.
- [x] Streaming LLM generation (`llm/streaming.py`) — done, but grounded
      in real `retrieved_chunks` from the start (not the isolated/
      hardcoded-context version this line originally described); native
      token-by-token streaming confirmed via `tests/unit/llm/`, real
      network TTFT still unmeasured (no API key available — ADR 0005).
      Bridged into LiveKit via `voice/adapter.py:LangGraphLLM` as of
      2026-08-25 (word-chunked, not truly incremental yet — same ADR
      0005 limitation, see ADR 0009).
- [x] Cartesia streaming TTS integration, starting synthesis on first
      clause — **done 2026-08-26** (`docs/adr/0012-cartesia-streaming-tts.md`):
      `voice/providers.py:build_tts()`, wired into `build_agent(tts=...)`
      via `entrypoint.py`. "Starting synthesis on first clause" is
      `AgentSession`'s own behavior once `tts=` is set — confirmed by
      reading the installed SDK, not built by this codebase; the LLM ->
      TTS pipe needed zero new adapter code (ADR 0012 "Decision").
- [ ] `LatencyTracker` wired into the real pipeline; TTFA measured for
      real, not just tested against stubs — the transport-layer analogs
      for both STT and TTS now exist for real (ADR 0010/0012:
      `voice/metrics.py:VoiceMetricsTracker.stt_summary()`/`tts_summary()`
      track real first-partial->final and first-audio latency); the
      in-graph `Stage.STT_FINAL_TRANSCRIPT`/`Stage.TTS_TTFB`
      `LatencyTracker` instruments themselves are still not wired to a
      real number (needs a real provider call, not just real wiring).
- [x] Barge-in handling (caller interrupts agent mid-reply) — **config +
      cancellation-safety done and tested against the real LangGraph
      graph, now also proven with TTS configured on the same `Agent`**
      (`docs/adr/0009-livekit-voice-layer.md`/`docs/adr/0012-cartesia-streaming-tts.md`);
      TTS audio actually halting mid-playback is still never exercised
      against real audio — no real Cartesia call has happened yet.

**Exit criteria**: a live call produces a spoken reply with measured p50
TTFA reported against the 500ms budget. **Not yet met** — a real
LiveKit server round-trip (and real provider credentials to measure real
TTFA against) remain open; see Phase 9/10/12 below for what *is* done.

## Phase 2 — Hybrid RAG

Goal: ground responses in real retrieved knowledge.

**RAG Foundation (2026-08-20)**: the items below marked done were built as
a standalone, framework-independent pipeline *ahead of* the Phase 1 voice
loop — see `docs/adr/0001-standalone-rag-foundation.md` for why, and for
the dense-only gap this deliberately leaves open. (Wired into
`agents/graph.py` as of 2026-08-24 — see below.)

**Hybrid RRF retrieval (2026-08-20)**: sparse (BM25) retrieval and
Reciprocal Rank Fusion added, same standalone scope — see
`docs/adr/0002-hybrid-rrf-retrieval.md`. **Evaluated, not assumed
better**: Hit Rate/MRR results were mixed at top_k=5 and a clear win at
top_k=3 on a small (12-doc) eval corpus; the required `asyncio.gather`
concurrent path measured *slower* than sequential at this CPU-bound
scale.

**Wired into `agents/graph.py` (2026-08-24)**: `rag/retriever.py:RagRetriever`
(dense + sparse RRF fusion, then lexical reranking — ADR 0002/0003) is now
what `retrieve_node` calls, via `get_retriever()` — see
`docs/adr/0004-wiring-retrieval-into-the-graph.md`. Measured end-to-end
through the compiled graph: 35.5ms p50 against the 120ms budget, 0/200
breaches.

**`generate_node` closed the loop (2026-08-24)**: grounded streaming LLM
generation, guardrails enforced in the system prompt plus a deterministic
short-circuit on empty evidence — see
`docs/adr/0005-streaming-llm-generation.md`. `response_is_grounded`
remains a shallow heuristic (chunks existed and generation produced
text), not per-claim verification — see the "Grounding enforcement" item
below, still open.

- [x] Document ingestion pipeline (`rag/ingestion.py`): chunking,
      embedding, indexing — into both `LocalVectorStore` (dense,
      `rag/vector_store.py`) and `BM25Index` (sparse,
      `rag/sparse_retriever.py`) from the same chunks; not yet Qdrant
- [x] Dense retrieval (`rag/dense_retriever.py:DenseRetriever`) — wired
      into `rag/retriever.py`/`agents/graph.py` (via hybrid+reranked, not
      called directly), not yet backed by Qdrant (`vector DB — Qdrant by
      default` still open)
- [x] Sparse retrieval (BM25) and fusion — `rag/sparse_retriever.py`,
      `rag/hybrid_retriever.py` (Reciprocal Rank Fusion, not
      `RAG_HYBRID_ALPHA`'s alpha-weighted blend — see the ADR for why).
      Metadata filtering, near-duplicate removal, and configurable top-K
      all included (`rag/filtering.py`, `hybrid_retriever.py:deduplicate`,
      `RagConfig`).
- [x] Source-attributed `RetrievedChunk`s wired into `AgentState` —
      `rag/retriever.py:RagRetriever.retrieve()` -> `.to_state_chunk()`;
      `retrieve_node` populates `state["retrieved_chunks"]` for real.
- [ ] Grounding enforcement in the LLM prompt/response
      (`response_is_grounded` becomes real, not a stub flag) — **partially
      done**: the system prompt now genuinely enforces grounding
      (`llm/prompts.py`: "NO EVIDENCE = NO FACTUAL CLAIM," verified
      present in every prompt) and a code-level short-circuit guarantees
      it for the empty-evidence case without relying on the model at all
      (ADR 0005). Still open: `response_is_grounded` itself is
      `bool(response_text)` — it reflects "did chunks exist and did
      generation produce text," not "is this specific claim supported by
      that specific chunk." Real per-claim verification (citation
      checking, entailment/similarity scoring, or a self-critique pass)
      is a separate, larger feature, not done here.
- [x] Retrieval latency measured (`scripts/benchmark_rag.py`,
      `scripts/evaluate_retrieval.py`, and now end-to-end through the
      compiled graph — ADR 0004) — foundation scale; re-measure once
      backed by Qdrant (see the ADRs for `LocalVectorStore`'s scaling
      limits and the `asyncio.gather` concurrency finding, now live on
      the graph's hot path per ADR 0004)

**Exit criteria**: agent answers domain questions correctly from ingested
docs, refuses/deflects when retrieval is empty or low-confidence, and
retrieval stays within budget.

## Phase 3 — Graph sophistication

Goal: move beyond `retrieve → generate` where the product needs it.

**Lexical reranking (2026-08-24)**: built standalone, same pattern as
Phase 2's hybrid work — see `docs/adr/0003-lexical-reranking.md`.
**Evaluated, not assumed better**: MRR +0.021 at both top_k=5 and top_k=3
with zero Hit Rate regression, ~0.5ms p50 latency overhead over hybrid
(0/200 budget breaches against the 120ms retrieval budget at up to
34-chunk scale) — kept. It's a *lexical* reranker (no cross-encoder/LLM
dependency, to stay latency-bounded), so it's a no-op on semantic-style
queries by design; see the ADR's "Limits" before treating this as a
finished semantic-quality win. **Wired into `rag/retriever.py`/
`agents/graph.py` as of 2026-08-24** — see
`docs/adr/0004-wiring-retrieval-into-the-graph.md`; `retrieve_node` calls
this reranked path, not bare hybrid or dense.

- [ ] Query rewriting / condensation node (multi-turn context into a
      retrieval-ready query)
- [ ] Conversation memory across turns within a session
- [x] Optional reranking node (only if it fits the retrieval budget, or
      moved off critical path) — `rag/reranker.py`, exposed as
      `RagPipeline.retrieve_reranked()` and, since ADR 0004, the method
      `retrieve_node` actually calls; fits the budget (measured, see ADR
      0003/0004), not moved off critical path since it didn't need to be.
- [x] Tool-calling nodes for actions beyond Q&A — **partially done
      (2026-08-25, Phase 8, see below)**: two real mock tools
      (`customer_lookup`, `order_status`) behind a strict-timeout,
      bounded-retry execution layer (`docs/adr/0008-tool-architecture.md`).
      The remaining router-recognized TOOL intents (`cancel`/
      `book_schedule`/`update_account`) still get the original graceful
      deflection — this item covers `check_status`-shaped intents only,
      not every action `agents/router.py`'s heuristic tier recognizes.

## Phase 4 — Production hardening

- [ ] Observability: tracing spans per stage, dashboards against latency
      budgets, alerting on sustained breaches
- [ ] Load testing concurrent calls
- [ ] Failover behavior per provider (STT/LLM/TTS outage handling)
- [ ] Security review, secrets management, rate limiting
- [ ] Deployment pipeline (containerization, staging/production configs)

## Phase 5 — (not yet scoped)

Reserved. Not yet defined — Phase 6/7/8 below were each pulled forward
under their own names before Phase 5 was ever written, same "build ahead
of the numbered sequence" pattern as Phase 2/3's work landing ahead of
Phase 1 (see ADR 0001). Phase 3's "real tool-calling nodes" item, one of
the likely candidates this reservation originally had in mind, is now
partially done (Phase 8, `docs/adr/0008-tool-architecture.md`) — two
mock tools, not the full set `agents/router.py`'s TOOL heuristic
recognizes.

## Phase 6 — Fast Router

Goal: classify every turn before any retrieval or generation runs, so
RAG/tool execution only happens when the turn actually needs it —
extremely low latency, deterministic where possible, no heavyweight
planner or LLM call for the routing decision itself.

**Built (2026-08-24)**, entirely standalone-testable but wired straight
into `agents/graph.py` as the new entry node (unlike RAG/LLM generation's
"standalone first, wire in later" pattern — there's no meaningful
standalone form for a *router*, its whole job is deciding what the graph
does next) — see `docs/adr/0006-fast-router.md`.

- [x] Router module (`agents/router.py`): `Route` enum (FAST/RAG/TOOL/
      FALLBACK), two deterministic tiers — regex/keyword heuristics, then
      hashing-embedding cosine similarity (`rag/embeddings.py`'s
      dependency-free provider, reused at a smaller dimension) as a
      fallback tier. No LLM call anywhere.
- [x] Graph wiring (`agents/graph.py`): `router_node` is the new entry
      point; conditional edges (`add_conditional_edges`) dispatch to
      `fast`/`retrieve→generate`/`tool`/`fallback` — proven (not just
      asserted) to skip retrieval/generation entirely on non-RAG routes
      via tests that make the underlying provider factories raise if
      they're ever reached off the RAG route.
- [x] New terminal nodes: `fast_node` (canned replies), `tool_node`
      (stub — Phase 3/5's real tool-calling doesn't exist yet, degrades
      gracefully rather than raising), `fallback_node` (fixed deflection).
- [x] New `router` latency budget stage (10ms;
      `configs/latency_budgets.yaml`, `utils/latency.py:Stage.ROUTER`) —
      `retrieval`'s budget trimmed 120ms→110ms to make room without
      changing `total_ttfa_target`, justified by ADR 0004's measured
      ~35.5ms p50 retrieval usage.
- [x] Evaluation dataset (`tests/fixtures/router_eval/`, 80 utterances,
      20/route) and evaluation script (`scripts/evaluate_router.py`:
      accuracy, confusion matrix, false-RAG rate, false-TOOL rate) — see
      the ADR for the full numbers (87.5% accuracy, 0.119 false RAG rate,
      0.017 false TOOL rate; FALLBACK accuracy on novel out-of-scope
      topics, 63.2%, is an honestly-reported open limitation).
- [x] Latency benchmark (`scripts/benchmark_router.py`, `LatencyTracker`
      against `Stage.ROUTER`) — p50 0.009ms against the 10ms budget,
      0/200 breaches.

**Exit criteria**: every turn is classified before retrieval/generation
run; FAST/TOOL/FALLBACK routes measurably never execute `retrieve_node`/
`generate_node`; router latency measured against a declared budget and
found negligible. Met — see ADR 0006.

## Phase 7 — Multi-tier caching

Not previously in this file — pulled forward the same way Phase 6 (Fast
Router) was pulled forward ahead of Phase 5 before Phase 5 was ever
scoped (ADR 0006's own precedent). Flagged explicitly here rather than
silently added; goal, not committed sequencing: reduce redundant
retrieval+generation work for repeated/near-repeated questions, ahead of
this file's own numbered order.

**Built (2026-08-25)**, wired straight into `agents/graph.py` as a
pre-retrieval short-circuit on the RAG route — see
`docs/adr/0007-multi-tier-caching.md`.

- [x] L1 session cache (`cache/session_cache.py`): recent turns + tool
      outputs, per `(namespace, session_id)`, TTL'd and bounded. The
      tool-output API has no writer yet — `tool_node` (Phase 6) is still
      a stub — same "built, not yet exploited" pattern as `tool_node`
      itself.
- [x] L2 exact-match response cache (`cache/response_cache.py`):
      normalized-query hash key, TTL'd, LRU-evicted, namespace-scoped.
- [x] L3 semantic response cache (`cache/semantic_cache.py`):
      embedding-similarity match via `rag/embeddings.py`'s
      `EmbeddingProvider` (dependency-free hashing by default, same
      family as `agents/router.py`'s own similarity tier), per-namespace
      TTL/LRU-bounded scan.
- [x] `CacheManager` (`cache/manager.py`): the graph-facing seam —
      `lookup_response()` (L2 then L3), `store_response()` (grounded
      responses only), `record_turn()`, invalidation, per-tier metrics.
- [x] Graph wiring (`agents/graph.py`): new `cache_lookup`/`cache_store`
      nodes; a hit skips `retrieve`/`generate` entirely — proven by
      tests, not just designed that way, same contract Phase 6's
      FAST/TOOL/FALLBACK routes already prove.
- [x] New `cache_lookup` latency budget stage (5ms;
      `configs/latency_budgets.yaml`, `utils/latency.py:Stage.CACHE_LOOKUP`)
      — `retrieval`'s budget trimmed 110ms→105ms to make room, same move
      Phase 6 made for `router`'s own 10ms budget.
- [x] Semantic threshold chosen empirically: `tests/fixtures/cache_eval/`
      (40 labeled pairs) + `scripts/evaluate_cache_threshold.py`
      (precision/recall/F1 sweep) — 0.46, biased toward precision over
      the sweep's best-F1 point, since a false cache hit serves a wrong
      answer verbatim (CLAUDE.md rule 4), not just an extra retrieval
      call.
- [x] Latency benchmark (`scripts/benchmark_cache.py`,
      `LatencyTracker`-based `cache_lookup_node()` latency, per-tier raw
      latency, and L3 scan cost at scale) — p50 0.10ms against the 5ms
      budget, 0/300 breaches.

**Exit criteria**: cache check happens before retrieval on every RAG
turn; a hit measurably never executes `retrieve_node`/`generate_node`;
namespace isolation and TTL/invalidation are tested, not assumed;
semantic threshold traced to a real evaluation run; cache lookup latency
measured against a declared sub-5ms budget and found negligible. Met —
see ADR 0007, including its honestly-reported L3 precision ceiling.

## Phase 8 — Tool architecture

Not previously in this file — pulled forward the same way Phase 6/7 were
pulled forward ahead of Phase 5 before Phase 5 was ever scoped (ADR
0006/0007's own precedent). Flagged explicitly here rather than silently
added. Closes the "routing decision is real, the action isn't" gap
Phase 3/6 both named for `Route.TOOL`/`tool_node`, for two concrete
intents.

**Built (2026-08-25)**, wired straight into `agents/graph.py:tool_node`
with no topology change — see `docs/adr/0008-tool-architecture.md`.

- [x] Standalone tool registry (`tools/registry.py:ToolRegistry`):
      keyword-overlap tool selection (reuses `rag/tokenize.py`),
      independent of `agents/router.py`'s own pattern tags.
      `build_tool_registry()`/`get_tool_registry()` mirror
      `rag/retriever.py`'s factory-plus-cache pair.
- [x] Two mock tools, typed + Pydantic-validated inputs
      (`tools/customer_lookup.py`, `tools/order_status.py`) — in-memory
      mock backends, `field_validator`-enforced ID shape, rejected before
      any execution is attempted.
- [x] Strict timeouts (`tools/execution.py:execute_tool()`,
      `asyncio.wait_for` per attempt — this codebase's first hard-timeout
      mechanism, not just a `LatencyTracker`-logged warning) + bounded
      exponential-backoff retry on transient failures only + structured
      key=value logging at every attempt.
- [x] Graceful `tool_node` failure handling: no tool matched, invalid
      input, timeout, exhausted retries — every path returns a fixed,
      non-fabricated fallback response, never raises into the graph.
- [x] New `tool_execution` latency budget stage (200ms;
      `configs/latency_budgets.yaml`, `utils/latency.py:Stage.TOOL_EXECUTION`)
      — an independent budget (TOOL is mutually exclusive with the RAG
      path, so nothing needed trimming), sized from `ToolConfig`'s own
      worst-case timeout/retry arithmetic (0.18s).
- [x] Closes ADR 0007's flagged gap: `cache/session_cache.py`'s L1
      tool-output API now has a real writer/reader
      (`CacheManager.cache_tool_output()`/`get_cached_tool_output()`).
- [x] Latency benchmark (`scripts/benchmark_tools.py`): `tool_node()` vs.
      the 200ms budget, raw `execute_tool()` overhead in isolation, a
      real hanging-tool timeout measurement through the full graph, and
      TOOL vs. FAST full-turn comparison.

**Exit criteria**: typed tool inputs validated before execution; a
hanging/failing tool measurably cannot block the turn past its declared
timeout; `tool_node` never crashes on any tested failure mode; tool
execution latency measured against a declared budget and found
negligible. Met — see ADR 0008, including its honestly-reported "only
two of four router TOOL intents have real tools" scope limit.

## Phase 9 — LiveKit voice layer

Not a new phase the way 6/7/8 were pulled forward ahead of an unwritten
Phase 5 — this **is** Phase 1's own "LiveKit room join, audio in/out,
agent worker process" item (above), done last instead of first, same
"build RAG/routing/caching/tools ahead of the voice loop" pattern ADR
0001 started. Named "Phase 9" here only because that's how this
session's own task was labeled — kept so a future session looking for
"Phase 9" finds it, cross-referenced with Phase 1's checkboxes above
rather than duplicating them.

**Built (2026-08-25)** — `src/voice_rag/voice/`: a real `livekit-agents`
1.x `Agent`/`AgentSession`, decoupled from `agents/graph.py` through
exactly one file — see `docs/adr/0009-livekit-voice-layer.md`.

- [x] LiveKit agent entry point + connection lifecycle
      (`voice/entrypoint.py:entrypoint()`, `voice/worker.py:main()`).
- [x] `AgentSession` with barge-in (`turn_handling=TurnHandlingOptions(...)`
      — the current, non-deprecated 1.x API, corrected from the
      deprecated flat kwargs the Phase 0 design doc assumed), VAD
      configuration (injectable, explicitly-logged when unconfigured),
      and lifecycle events wired to structured logging +
      `voice/metrics.py`.
- [x] Clean adapter (`voice/adapter.py:LangGraphLLM`/`LangGraphLLMStream`/
      `run_turn()`) — the *only* file importing both `livekit.agents` and
      `voice_rag.agents.graph`; recognized text in, streamed tokens out,
      exactly the task's "eventually" seam, now real.
- [x] Barge-in cancellation safety, proven against the real graph (not
      just asserted): `asyncio.CancelledError` is `BaseException`, so
      none of `agents/graph.py`'s `except Exception:` fail-soft nodes can
      swallow it — `tests/unit/voice/test_adapter.py` cancels an
      in-flight turn mid-flight through the real `retrieve_node`/
      `generate_node` and confirms it propagates.
- [x] 54 new unit tests against real SDK types (`tests/unit/voice/`);
      **zero changes to any pre-existing test** — the full suite (373
      tests before this phase) passed unmodified, confirming the
      decoupling claim, not just the file layout.

**Exit criteria** (for this specific decoupled-orchestration slice, not
Phase 1's full "live call" criteria — see Phase 1 above for what's
still open): a real `Agent`/`AgentSession` structure exists; barge-in is
configured and its cancellation path is proven safe; the LangGraph
adapter streams correctly for every route (FAST/RAG/TOOL); the existing
LangGraph/RAG/cache/tools test suite is completely unaffected. Met — see
ADR 0009, including its honestly-reported "no STT/TTS/VAD provider
wired, no real LiveKit server ever exercised" limits (STT/VAD closed by
Phase 10, TTS closed by Phase 12, both below; no real LiveKit server
round-trip is still the one open item from this list).

## Phase 10 — Deepgram Nova-3 STT + Silero VAD

Same pattern as Phase 9: this **is** Phase 1's "Deepgram Nova-3 streaming
STT integration" checkbox (above), given the Agent its "ears," not a new
phase pulled forward ahead of an unwritten one. Named "Phase 10" because
that's how this session's task was labeled.

**Built (2026-08-26)** — `src/voice_rag/voice/providers.py`: real
`deepgram.STT`/`silero.VAD` construction, wired into
`agent.py:build_agent()`'s pre-existing `stt`/`vad` injection points via
`entrypoint.py` — see `docs/adr/0010-deepgram-stt-silero-vad.md`.

- [x] `voice/providers.py:build_stt()`/`get_stt()` — Deepgram Nova-3,
      `None`-able (explicitly logged) when `DEEPGRAM_API_KEY` is unset,
      the same unconfigured-is-valid contract `rag/retriever.py`
      established.
- [x] `voice/providers.py:build_vad()`/`get_vad()` — Silero, `None`-able
      (explicitly logged) only if the local ONNX model load itself fails
      (no API key needed; confirmed to load offline in ~36ms).
- [x] Low-latency turn detection: `endpointing_ms=25` (Deepgram, made
      explicit), `vad_min_silence_duration_seconds` 0.55s -> 0.35s,
      `endpointing_min_delay_seconds` 0.5s -> 0.3s — each named and
      justified individually, not a blanket re-tune (ADR 0010).
- [x] STT latency telemetry: `voice/metrics.py:VoiceMetricsTracker.
      on_user_input_transcribed()`/`stt_summary()` — real first-partial
      -> final-transcript duration per turn, logged against a 150ms
      budget with a breach warning.
- [x] LangGraph handoff proven unchanged: a new test drives
      `agent.llm.chat()` against the real compiled graph with STT/VAD
      configured (not `None`), confirming ADR 0009's adapter seam is
      undisturbed by this phase.
- [x] `pyproject.toml`: `deepgram-sdk` (wrong package family) removed;
      `livekit-plugins-deepgram`/`livekit-plugins-silero` added.
- [x] 26 new unit tests (`tests/unit/voice/test_providers.py`, new;
      additions across `test_config.py`/`test_metrics.py`/
      `test_session.py`/`test_entrypoint.py`/`test_agent.py`); **zero
      changes to any pre-existing test** — the full suite (427 tests
      before this phase) passed unmodified.

**Exit criteria** (STT/VAD slice only — TTS remains Phase 1's open item):
a real STT and a real VAD are constructed from project config and
injected into the `Agent`, both fail soft (not crash) when unconfigured;
VAD/endpointing configuration is directed toward lower turn-detection
latency; STT latency is measured and logged per turn against a budget;
the LangGraph handoff is proven unaffected; the existing test suite is
completely unaffected. Met — see ADR 0010, including its honestly-
reported "no real Deepgram API key/network round-trip exercised yet,
TTS still unwired (closed by Phase 12 below), VAD/endpointing tuning not
load-tested" limits.

## Phase 12 — Cartesia Sonic streaming TTS

Same pattern as Phase 9/10: this **is** Phase 1's "Cartesia streaming TTS
integration" checkbox (above), giving the Agent its voice — the last of
ADR 0009's three unwired provider slots. Named "Phase 12" because that's
how this session's task was labeled (no "Phase 11" exists in this
project's own numbering; sessions are labeled by the task that started
them, not a strict sequential count — same as Phase 9's own note).

**Built (2026-08-26)** — `src/voice_rag/voice/providers.py` gains
`build_tts()`/`get_tts()`, wired into `agent.py:build_agent()`'s
pre-existing `tts` injection point via `entrypoint.py` — see
`docs/adr/0012-cartesia-streaming-tts.md`.

- [x] `voice/providers.py:build_tts()`/`get_tts()` — Cartesia Sonic,
      `None`-able (explicitly logged) when `CARTESIA_API_KEY` is unset,
      the same unconfigured-is-valid contract `build_stt()`/`build_vad()`
      already established.
- [x] **Found and fixed**: `Settings.cartesia_model` defaulted to the
      invalid `"sonic-english"` (a Phase 0 guess, never checked against
      the actual plugin); corrected to `"sonic-3"`, confirmed valid by
      inspecting the installed `TTSModels` literal.
- [x] LLM -> TTS piping and barge-in TTS cancellation confirmed to need
      zero new code: `AgentSession` already owns both (`SpeechHandle.
      interrupt()` -> `_cancel()` + `audio_output.clear_buffer()`,
      confirmed by reading the installed SDK source) — `voice/adapter.py`
      is untouched by this phase, proven by a zero-diff run.
- [x] TTS first-audio latency telemetry: `voice/metrics.py:
      VoiceMetricsTracker.on_conversation_item_added()`/`tts_summary()`
      — reads `AgentSession`'s own precise `tts_node_ttfb` metric off
      each assistant `ChatMessage`, logged against an 80ms budget with a
      breach warning.
- [x] A dedicated test proves barge-in cancellation still propagates
      cleanly out of an in-flight `LangGraphLLMStream` with a TTS
      configured on the same `Agent` — the task's "confirm interruption/
      cancellation logic applies to the audio stream" ask.
- [x] `pyproject.toml`: `cartesia` (vendor SDK, never actually installed)
      removed; `livekit-plugins-cartesia` added.
- [x] 15 new unit tests across `test_providers.py`/`test_metrics.py`/
      `test_session.py`/`test_entrypoint.py`/`test_agent.py`; **zero
      changes to any pre-existing test, and zero changes to
      `voice/adapter.py`** — the full suite (453 tests before this
      phase) passed unmodified.

**Exit criteria**: a real TTS is constructed from project config and
injected into the `Agent`, fails soft (not crash) when unconfigured; the
LLM -> TTS pipe and barge-in cancellation are confirmed (by SDK
inspection + a dedicated test) to need no new code in this codebase; TTS
first-audio latency is measured and logged per turn against a budget; the
existing test suite is completely unaffected. Met — see ADR 0012,
including its honestly-reported "no real Cartesia API key/network
round-trip exercised yet, TTS-halting-real-audio verified by source
inspection only, model choice not empirically compared" limits.

## Phase 13 — Voice-RAG integration verification

Not previously in this file — pulled forward the same way Phase 6/7/8/9
were pulled forward ahead of an unwritten Phase 5/11 (ADR 0006's own
precedent), flagged explicitly here rather than silently added. Every
component (LiveKit, Deepgram, Fast Router, Hybrid RAG, LangGraph, LLM
streaming, Cartesia) already existed by the end of Phase 12 — this phase
is a verification pass across all of them plus one concrete gap it
surfaced and closed: structured telemetry never actually produced a
consolidated per-turn total.

**Built (2026-08-29)** — see
`docs/adr/0013-voice-rag-integration-verification.md`.

- [x] No blocking synchronous call on the critical path — verified by
      inspecting `agents/graph.py`/`voice/adapter.py` and every provider
      call chain; the only file I/O on disk (`rag/vector_store.py`) only
      ever runs at `build_retriever()` construction time, never inside
      `retrieve_node`.
- [x] RAG/LangGraph/cache/tools tests stay isolated from LiveKit —
      verified by grep (no `import livekit` outside `voice/`) and by
      running those suites standalone (352 passed, 7 skipped, zero
      LiveKit involvement).
- [x] **Found and closed**: `Stage.STT_FINAL_TRANSCRIPT`/`Stage.TTS_TTFB`
      were declared in `utils/latency.py` but never measured anywhere;
      no `total_response_ms` existed. `voice/metrics.py:VoiceMetricsTracker`
      gains `record_graph_latency()`/`total_response_summary()`,
      correlating the graph's own `latency_ms` with STT/TTS into one
      `voice_turn_latency_summary` log line per turn carrying
      `stt_final_ms`/`router_ms`/`retrieval_ms`/`llm_ttft_ms`/
      `tts_first_audio_ms`/`total_response_ms`, checked against the
      500ms `total_ttfa_target` budget.
- [x] Simulated end-to-end verification (`scripts/benchmark_voice_integration.py`)
      — drives the real compiled graph against the real fixture RAG
      corpus across FAST/RAG/TOOL routes, feeding the real consolidation
      path: 0/180 `total_response_ms` budget breaches (p50 99.1ms, p95
      125.5ms, p99 133.3ms) — STT/TTS timings synthetic (no real
      Deepgram/Cartesia credentials in this environment), router/
      retrieval/tool_execution real.
- [x] Consolidated latency baseline (`docs/benchmarks/latency_baseline_summary.md`)
      — every prior phase's own measured p50/p95/p99, in one table,
      honestly marking which stages (STT/LLM TTFT/TTS) have never been
      measured against a real provider.

**Exit criteria**: no blocking I/O found on the critical path; RAG/
LangGraph tests proven isolated from LiveKit by both static check and a
standalone test run; all six named telemetry fields genuinely captured
and logged per turn, not just declared; a simulated end-to-end run
against the real graph completes within budget; a consolidated baseline
latency summary exists. Met — see ADR 0013, including its honestly-
reported "STT/LLM TTFT/TTS still unmeasured against a real provider, no
real LiveKit server round-trip" open gaps (unchanged from ADR 0005/0009/
0010/0012 — this phase verifies and consolidates, it does not close
those).

## Explicitly deferred / not planned

- Non-voice channels (see `ARCHITECTURE.md` non-goals)
- Custom model fine-tuning
- Multi-language support (single-language, `DEEPGRAM_LANGUAGE=en-US`, for
  initial phases)

## How to update this file

Check a box only when the exit criteria for that phase item is actually
met, not when code is merged but unverified. When a phase is fully
complete, update `PROJECT_STATUS.md`'s "current phase" and add an entry to
`CHANGELOG.md`.
