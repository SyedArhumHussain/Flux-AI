# PROJECT_STATUS.md

Live status snapshot. Update this when a roadmap phase's status actually
changes — see `ROADMAP.md` for the full phase plan.

**Last updated**: 2026-08-29 (Phase 13)
**Current phase**: Phase 13 (voice-RAG integration verification) complete
— every component built through Phase 12 (LiveKit, Deepgram, Fast
Router, Hybrid RAG, LangGraph, LLM streaming, Cartesia) is now verified
end to end: no blocking I/O on the critical path, RAG/LangGraph tests
proven isolated from LiveKit, and structured telemetry closed a real gap
— `stt_final_ms`/`router_ms`/`retrieval_ms`/`llm_ttft_ms`/
`tts_first_audio_ms`/`total_response_ms` are now all genuinely captured
and logged in one consolidated per-turn line (previously two
disconnected instruments, with `total_response_ms` not existing at all —
see `docs/adr/0013-voice-rag-integration-verification.md`). A simulated
end-to-end run against the real compiled graph (0/180 budget breaches)
and a consolidated latency baseline
(`docs/benchmarks/latency_baseline_summary.md`) are both new this
session. Below this line: Phase 0 validated; RAG Foundation + Hybrid (RRF)
retrieval + lexical reranking built standalone (ahead of `ROADMAP.md`
Phase 1/2, Phase 3's reranking item pulled forward the same way), wired
into `agents/graph.py` (`retrieve_node`), `generate_node` real too —
grounded streaming LLM generation via `llm/streaming.py` — the graph's
entry point is a Fast Router (`ROADMAP.md` Phase 6): every turn is
classified into FAST/RAG/TOOL/FALLBACK before retrieval or generation
ever runs, deterministically, no LLM call — the RAG route also passes
through a **multi-tier cache check** (`ROADMAP.md` Phase 7): L1 session /
L2 exact-match / L3 semantic, checked pre-retrieval, a hit short-circuits
`retrieve`/`generate` entirely — the TOOL route is real too (`ROADMAP.md`
Phase 8): `tool_node` executes one of two mock tools (`customer_lookup`,
`order_status`) behind a strict-timeout, bounded-retry execution layer,
instead of the fixed stub reply it returned before — and now a real
**LiveKit `Agent`/`AgentSession` voice orchestration layer** exists
(`src/voice_rag/voice/`, `ROADMAP.md` Phase 9 — this session's label for
Phase 1's own "LiveKit room join, audio in/out, agent worker process"
item, done last instead of first, same pattern ADR 0001 started), wired
to the compiled graph through exactly one adapter file
(`voice/adapter.py:LangGraphLLM`) so `agents/graph.py` stays entirely
LiveKit-unaware — and the Agent now has real **ears** too (`ROADMAP.md`
Phase 10, this session): Deepgram Nova-3 streaming STT + Silero VAD, wired
via a new `voice/providers.py` factory into `agent.py:build_agent()`'s
existing `stt`/`vad` injection points, with VAD/endpointing tuned toward
low-latency turn detection and real per-turn STT latency (first partial
-> final transcript) tracked and logged against a budget — and now
(`ROADMAP.md` Phase 12, this session) the Agent has a **voice** too:
Cartesia Sonic streaming TTS, wired the same way via
`voice/providers.py:build_tts()`/`get_tts()` into `build_agent()`'s
pre-existing `tts` injection point, with real per-turn TTS first-audio
latency (`tts_node_ttfb`, an SDK-native precise signal, not derived)
tracked and logged against the 80ms `Stage.TTS_TTFB` budget. The LiveKit
voice loop's transport half — real STT/VAD/TTS all wired, barge-in
cancellation proven with all three configured — is now complete; no real
LiveKit server round-trip has been exercised — every voice test mocks
that network boundary; the core `retrieve -> generate` RAG loop still
only executes on a cache miss on the RAG route (with a real
`ANTHROPIC_API_KEY`/`OPENAI_API_KEY` configured). See
`docs/adr/0001-standalone-rag-foundation.md`,
`docs/adr/0002-hybrid-rrf-retrieval.md`,
`docs/adr/0003-lexical-reranking.md`,
`docs/adr/0004-wiring-retrieval-into-the-graph.md`,
`docs/adr/0005-streaming-llm-generation.md`,
`docs/adr/0006-fast-router.md`,
`docs/adr/0007-multi-tier-caching.md`,
`docs/adr/0008-tool-architecture.md`,
`docs/adr/0009-livekit-voice-layer.md`,
`docs/adr/0010-deepgram-stt-silero-vad.md`,
`docs/adr/0012-cartesia-streaming-tts.md`, and
`docs/adr/0013-voice-rag-integration-verification.md`.

## What exists right now

- **Voice-RAG integration verification** (`ROADMAP.md` Phase 13) — see
  `docs/adr/0013-voice-rag-integration-verification.md`:
  - `voice/metrics.py:VoiceMetricsTracker.record_graph_latency()`/
    `total_response_summary()` — correlates the graph's own `latency_ms`
    (router/cache_lookup/retrieval/llm_ttft/tool_execution) with STT/TTS
    latency into one consolidated `voice_turn_latency_summary` log line
    per turn (`stt_final_ms`/`router_ms`/`cache_lookup_ms`/
    `retrieval_ms`/`llm_ttft_ms`/`tool_execution_ms`/`tts_first_audio_ms`/
    `total_response_ms`), checked against the 500ms `total_ttfa_target`
    budget. `metrics_tracker` threaded through `build_agent()` ->
    `LangGraphLLM`/`LangGraphLLMStream` (`voice/adapter.py`), `None`-able
    like `stt`/`tts`/`vad`, zero effect on `agents/graph.py`.
  - `scripts/benchmark_voice_integration.py` — simulated end-to-end run
    through the real compiled graph + real fixture RAG corpus, all three
    routes (FAST/RAG/TOOL), feeding the real consolidation path.
  - `docs/benchmarks/latency_baseline_summary.md` — every prior phase's
    own measured p50/p95/p99 in one table, honestly marking which stages
    (STT/LLM TTFT/TTS) have never been measured against a real provider.

- Full repository structure (`src/voice_rag`, `tests/`, `docs/`, `configs/`).
- All governance docs (`CLAUDE.md`, `AGENTS.md`, `ARCHITECTURE.md`,
  `ROADMAP.md`, `CHANGELOG.md`) and subsystem development guides
  (`docs/development/*.md`).
- `pyproject.toml` with the core stack (Python, FastAPI, LangGraph) and
  `voice`/`rag`/`dev` extras for later phases.
- `.env.example` covering every planned provider and latency budget.
- Minimal FastAPI app (`/health`, `/ready`) — runnable.
- LangGraph graph, entry point **`router`** (`ROADMAP.md` Phase 6 — see
  ADR 0006), typed `AgentState`, compiles and executes end-to-end:
  - `router_node`: classifies every turn into FAST/RAG/TOOL/FALLBACK via
    `agents/router.py:route_query()` — two deterministic tiers (regex/
    keyword heuristics, then hashing-embedding cosine similarity), **no
    LLM call**. Conditional edges (`add_conditional_edges`) dispatch on
    the result; FAST/TOOL/FALLBACK routes never execute
    `retrieve_node`/`generate_node` — proven by tests, not just designed
    that way. Budgeted/measured with `LatencyTracker` against a new
    `router` stage (10ms).
  - `fast_node`/`tool_node`/`fallback_node`: new terminal nodes for the
    non-RAG routes — canned replies (`fast`), real mock-tool execution
    (`tool` — `customer_lookup`/`order_status`, `ROADMAP.md` Phase 8, see
    below; other TOOL intents still get a graceful stub), and a fixed
    deflection (`fallback`). Neither `fast` nor `fallback` do retrieval
    or call an LLM; `tool` does real (mocked) work under a strict
    timeout.
  - `retrieve_node`: hybrid + reranked retrieval via
    `rag/retriever.py:get_retriever()`, budgeted/measured with
    `LatencyTracker`, fails soft into no chunks (ADR 0004). Only reached
    on the RAG route.
  - `generate_node`: grounded streaming LLM generation via
    `llm/streaming.py:stream_response()` — dense system prompt with the
    voice + grounding guardrails (conversational/short-sentence phrasing,
    "no evidence, no factual claim," never naming internal RAG
    mechanics), a deterministic no-LLM-call short-circuit when
    `retrieved_chunks` is empty, TTFT isolated and measured with
    `LatencyTracker`, fails soft on generation errors (ADR 0005). Only
    reached on the RAG route, after `retrieve_node`.
  - Real-time voice transport (`voice/`) — orchestration is real
    (`ROADMAP.md` Phase 9, see below); no real STT/TTS provider is wired
    yet, so a live caller still can't be heard or spoken to. The graph
    itself still just produces a grounded text answer; `voice/adapter.py`
    is what would carry it to a real caller once STT/TTS exist.
- **Fast Router** (`src/voice_rag/agents/router.py`) — see ADR 0006 for
  the full design and evaluation:
  - `Route` enum (FAST/RAG/TOOL/FALLBACK); `classify_by_heuristic()`
    (regex/keyword, sub-microsecond) and `classify_by_similarity()`
    (hashing-embedding cosine similarity against canonical examples, with
    a token-overlap gate against spurious hash-collision matches — added
    after the first evaluation run surfaced that exact failure mode);
    `route_query()` orchestrates both tiers, RAG as the safe default when
    neither is confident.
  - `tests/fixtures/router_eval/` (80 labeled utterances, 20/route) +
    `scripts/evaluate_router.py` (accuracy, confusion matrix, false-RAG/
    false-TOOL rate) + `scripts/benchmark_router.py`
    (`LatencyTracker`-based `router_node()` latency).
- **Multi-tier caching** (`src/voice_rag/cache/`) — see ADR 0007 for the
  full design and evaluation:
  - L1 `session_cache.py` (per-`(namespace, session_id)` recent turns +
    tool outputs, TTL'd/bounded — tool-output API has no writer yet,
    `tool_node` is still a stub), L2 `response_cache.py` (exact-match,
    normalized-query hash key, TTL'd, LRU-evicted), L3
    `semantic_cache.py` (embedding-similarity, reuses
    `rag/embeddings.py`'s `EmbeddingProvider`, per-namespace TTL/LRU
    scan). `CacheManager` (`manager.py`) is the graph-facing seam —
    `lookup_response()` (L2 then L3), `store_response()` (grounded
    responses only), `record_turn()`, invalidation, per-tier metrics —
    `build_cache_manager()`/`get_cache_manager()` (`@lru_cache`) mirror
    `rag/retriever.py`'s factory-plus-cache pair.
  - `agents/graph.py`: new `cache_lookup`/`cache_store` nodes, RAG route
    only, between `router` and `retrieve`. A hit skips `retrieve`/
    `generate` entirely — proven by tests, not just designed that way,
    the same contract FAST/TOOL/FALLBACK already prove (ADR 0006).
    `AgentState` gained `namespace` (input), `cache_hit`/`cache_tier`
    (diagnostic).
  - New `cache_lookup` latency budget stage (5ms;
    `configs/latency_budgets.yaml`, `Stage.CACHE_LOOKUP`) —
    `retrieval`'s budget trimmed 110ms→105ms to make room, same move
    ADR 0006 made for `router`'s 10ms.
  - `tests/fixtures/cache_eval/` (40 labeled paraphrase/hard_negative/
    unrelated pairs) + `scripts/evaluate_cache_threshold.py`
    (precision/recall/F1 sweep — chose the L3 similarity threshold,
    0.46, empirically) + `scripts/benchmark_cache.py`
    (`LatencyTracker`-based `cache_lookup_node()` latency + per-tier raw
    latency + L3 scan cost at scale).
- **Tool architecture** (`src/voice_rag/tools/`) — see ADR 0008 for the
  full design and evaluation:
  - `base.py:Tool` (structural `Protocol`, same family as
    `Retriever`/`EmbeddingProvider`/`StreamingLLMProvider`),
    `types.py` (`ToolResult`, `TransientToolError`,
    `ToolExecutionOutcome`, `BaseToolInput`), `config.py:ToolConfig`
    (timeout/retry policy, `from_env()`).
  - `execution.py:execute_tool()` — this codebase's first hard-timeout
    mechanism (`asyncio.wait_for` per attempt, cancels rather than just
    logging a breach), bounded exponential-backoff retry on
    `TransientToolError`/timeout only (any other exception is permanent,
    not retried), structured key=value logging at every attempt, never
    raises (always returns a `ToolExecutionOutcome`).
  - `registry.py:ToolRegistry` — standalone name -> `Tool` map plus
    `select_for_query()` (keyword-overlap match against
    `user_transcript`, reuses `rag/tokenize.py`, independent of
    `agents/router.py`'s own pattern tags). `build_tool_registry()`/
    `get_tool_registry()` (`@lru_cache`) mirror `rag/retriever.py`'s
    factory-plus-cache pair.
  - `customer_lookup.py`/`order_status.py` — the two shipped mock tools:
    typed, `field_validator`-enforced Pydantic inputs; in-memory mock
    "backends"; `simulated_latency_seconds`/`fail_next_n_calls`
    test-hook constructor knobs (unused by the production registry).
  - `agents/graph.py`: `tool_node` real — select -> extract + validate
    input -> check L1 cache (`cache/session_cache.py`'s tool-output
    tier, via two new `CacheManager` wrappers,
    `get_cached_tool_output()`/`cache_tool_output()`, closing the gap
    ADR 0007 flagged) -> execute under `execute_tool()` plus an outer
    `asyncio.wait_for` safety net. Every failure path (no tool matched,
    invalid input, timeout, exhausted retries) returns a fixed,
    non-fabricated fallback — never raises. `AgentState` gained
    `tool_name`/`tool_success` (diagnostic). Graph topology unchanged —
    `tool` still edges straight to `END`.
  - New `tool_execution` latency budget stage (200ms;
    `configs/latency_budgets.yaml`, `Stage.TOOL_EXECUTION`) — an
    independent budget, not carved from the RAG path's (TOOL is
    mutually exclusive with it), sized from `ToolConfig`'s own
    worst-case timeout/retry arithmetic (0.18s).
  - `scripts/benchmark_tools.py` (`LatencyTracker`-based `tool_node()`
    latency, raw `execute_tool()` overhead in isolation, a real
    hanging-tool timeout measurement through the full graph, TOOL-vs-FAST
    full-turn comparison).
- **LiveKit voice layer** (`src/voice_rag/voice/`) — see ADR 0009 for
  the full design and evaluation:
  - `config.py:VoiceConfig` — barge-in/endpointing/turn-detection
    tunables (`from_env()`), defaults mirroring `livekit-agents`' own
    documented defaults (no real call data yet to tune empirically).
  - `adapter.py` — the **only** module importing both `livekit.agents`
    and `voice_rag.agents.graph`: `run_turn()` (plain Python, calls
    `compile_graph().ainvoke()`), `LangGraphLLM`/`LangGraphLLMStream` (a
    custom `livekit.agents.llm.LLM` plugin — `AgentSession` treats it
    exactly like an Anthropic/OpenAI plugin). Streams `response_text`
    word-chunked (inherits ADR 0005's "fully buffered, not truly
    incremental" limitation). Barge-in cancellation needs no try/except:
    `asyncio.CancelledError` is `BaseException`, so none of
    `agents/graph.py`'s `except Exception:` fail-soft nodes swallow it —
    proven by a test that cancels mid-flight through the real graph.
  - `agent.py:build_agent()` — the LiveKit `Agent` persona, `llm` always
    `LangGraphLLM`; `stt`/`tts`/`vad` injectable, default `None`
    (unconfigured, explicitly logged, not silently missing) — as of
    Phase 10/12 (below), `entrypoint.py` passes real `stt`/`vad`/`tts`
    through these same parameters, unchanged signature.
  - `session.py` — `VoiceSession` (thin per-call data holder, unchanged
    contract) + `build_agent_session()` (maps `VoiceConfig` onto
    `AgentSession(turn_handling=...)`, the current non-deprecated 1.x
    API — the deprecated flat `allow_interruptions=` kwargs were found
    and avoided, not used) + `register_event_handlers()` (5 lifecycle
    events -> structured logs + `metrics.py`).
  - `metrics.py:VoiceMetricsTracker` — turns `agent_state_changed`'s
    `thinking -> speaking` transition into a per-turn duration, logged
    with a budget-breach warning; deliberately coarser than
    `LatencyTracker` since no real STT/TTS existed yet to time precisely
    (Phase 10/12, below, add real STT- and TTS-latency rollups alongside
    this one — the TTS one from a precise SDK-native signal, not a
    derived one).
  - `entrypoint.py`/`worker.py` — connection lifecycle
    (`entrypoint(ctx)`) and the worker process entry point (`main()`,
    `WorkerOptions`/`cli.run_app`).
  - `pipeline.py` (Phase 0 stub) removed — superseded, nothing imported
    it.
  - `pyproject.toml`: `livekit-agents` pin corrected `>=0.11,<1.0` ->
    `>=1.5,<2.0` (Phase 0's pin predated the package ever being
    installed). `openai` bumped `>=1.40,<2.0` -> `>=2.0,<3.0` in the
    `llm`/`rag` extras — forced by `livekit-agents` hard-requiring
    `openai<3,>=2` transitively; verified source-compatible (this
    project's two call sites unchanged in openai 2.x) before bumping,
    not assumed.
- **Deepgram Nova-3 STT + Silero VAD** (`src/voice_rag/voice/`, `ROADMAP.md`
  Phase 10) — see ADR 0010 for the full design and evaluation:
  - `providers.py` (new) — `build_stt()`/`get_stt()`/`build_vad()`/
    `get_vad()`, mirroring `rag/retriever.py`'s factory-plus-cache pair.
    `entrypoint.py` now passes `get_stt()`/`get_vad()` into
    `agent.py:build_agent()`'s existing `stt`/`vad` parameters, unchanged
    signature. Both stay `None`-able and explicitly logged (not a crash)
    when unconfigured — a missing `DEEPGRAM_API_KEY` or a `silero.VAD.load()`
    failure degrades the same way an unset `RAG_DOCS_DIR` already does.
  - Low-latency turn detection, tuned explicitly: `deepgram.STT(model=
    "nova-3", endpointing_ms=25, interim_results=True, ...)`;
    `VoiceConfig` gained `vad_min_speech_duration_seconds`/
    `vad_min_silence_duration_seconds` (0.55s SDK default -> 0.35s)/
    `vad_activation_threshold`/`vad_prefix_padding_duration_seconds`, and
    `endpointing_min_delay_seconds` lowered 0.5s -> 0.3s — each change
    named and justified individually (ADR 0010), not a blanket re-tune.
    `turn_detection` stays `"stt"` (Deepgram's own finality signal, not
    VAD-only) — a deliberate non-change.
  - `metrics.py:VoiceMetricsTracker` gained
    `on_user_input_transcribed(is_final)`/`stt_summary()` — real
    first-partial -> final-transcript STT latency per turn, logged
    against a 150ms budget (`voice_stt_partial_to_final_ms`, warns on
    breach), rolled into the session-close/shutdown-summary log lines
    (`stt_p50_ms`/`stt_p95_ms`) alongside the pre-existing
    `thinking_p50_ms`/`thinking_p95_ms`. `summary()`/`stt_summary()` now
    share one `_rollup()` helper (factored out, not duplicated).
    `session.py`'s existing `user_input_transcribed` handler calls this
    alongside (not instead of) its pre-existing transcript-content log
    lines.
  - `pyproject.toml`: `deepgram-sdk` (the wrong package family, ADR 0009's
    own finding) removed from the `voice` extra; `livekit-plugins-deepgram`/
    `livekit-plugins-silero` (`>=1.5,<2.0`, matching the already-pinned
    `livekit-agents` 1.7.0) added. `cartesia` (TTS, same wrong-family gap)
    left untouched — not this phase's job.
  - The LangGraph handoff (ADR 0009's `LangGraphLLM`/`run_turn()` seam) is
    unchanged by construction — STT/VAD are `Agent`-level config, the
    adapter seam is `AgentSession`-level — proven directly by a new test
    that drives `agent.llm.chat()` against a real compiled-graph response
    with STT/VAD configured (not `None`).
- **Cartesia Sonic streaming TTS** (`src/voice_rag/voice/`, `ROADMAP.md`
  Phase 12) — see ADR 0012 for the full design and evaluation:
  - `providers.py`: `build_tts()`/`get_tts()` — same factory-plus-cache
    shape as `build_stt()`/`build_vad()`. `entrypoint.py` now passes
    `get_tts()` into `agent.py:build_agent()`'s existing `tts` parameter,
    alongside `get_stt()`/`get_vad()`. `None`-able and explicitly logged
    (not a crash) when `CARTESIA_API_KEY` is unset — same contract as
    STT/VAD.
  - The LLM -> TTS pipe and barge-in cancellation needed **zero new
    code**: confirmed by reading the installed `livekit-agents` SDK
    source (`SpeechHandle.interrupt()` -> `_cancel()`, plus
    `audio_output.clear_buffer()` on an interrupted handle) that
    `AgentSession` already owns both, the same "configure it, don't
    rebuild it" contract ADR 0009 established for turn detection.
    `voice/adapter.py` is untouched by this phase — proven by a zero-diff
    run, not just claimed. A new test
    (`test_barge_in_cancellation_still_propagates_with_tts_configured`)
    confirms `asyncio.CancelledError` still propagates cleanly out of an
    in-flight `LangGraphLLMStream` with a (mocked) TTS configured on the
    same `Agent`.
  - `metrics.py:VoiceMetricsTracker` gained
    `on_conversation_item_added(item)`/`tts_summary()` — real TTS
    first-audio latency per turn, read directly off `AgentSession`'s own
    `tts_node_ttfb` metric (attached to each assistant `ChatMessage`, a
    *precise* SDK-measured signal, not derived from two wall-clock
    timestamps the way STT's own tracking has to be), logged against an
    80ms budget (`voice_tts_first_audio_ms`, warns on breach), rolled
    into session-close/shutdown-summary log lines (`tts_p50_ms`/
    `tts_p95_ms`) alongside the pre-existing `thinking_*`/`stt_*` fields.
  - `pyproject.toml`: `cartesia` (the vendor SDK, never actually
    installed in this environment) removed from the `voice` extra;
    `livekit-plugins-cartesia` (`>=1.5,<2.0`) added, matching the other
    two plugin pins.
  - **Found and fixed**: `Settings.cartesia_model` defaulted to
    `"sonic-english"` — not a valid model for the installed plugin
    (`TTSModels` is `"sonic" | "sonic-2" | "sonic-lite" | "sonic-preview"
    | "sonic-turbo" | "sonic-3"`, confirmed by inspection). Corrected to
    `"sonic-3"` (also the SDK's own default) in `Settings`,
    `.env.example`, and the `rag_eval` fixture doc that documents this
    project's own TTS config.
- `LatencyTracker` utility implementing the budget-enforcement contract
  from `CLAUDE.md`, exercised by `scripts/benchmark_rag.py`,
  `scripts/benchmark_llm.py`, `scripts/benchmark_router.py`,
  `scripts/benchmark_cache.py`, `scripts/benchmark_tools.py`,
  `tests/integration/rag/test_hybrid_integration.py`, and every graph
  node with a declared budget (`router_node`, `cache_lookup_node`,
  `retrieve_node`, `generate_node`, `tool_node`).
- **Streaming LLM generation** (`src/voice_rag/llm/`), the graph-facing
  half of the loop `rag/` feeds:
  - `providers.py`: `StreamingLLMProvider` Protocol (mirrors
    `rag/retriever.py`'s pattern) + `AnthropicStreamingProvider`/
    `OpenAIStreamingProvider` (official SDKs, lazy-imported,
    `Settings.llm_provider`-selected) + `build_llm_provider()`/
    `get_llm_provider()` (mirrors `rag/retriever.py:build_retriever`/
    `get_retriever`'s factory-plus-cache pair exactly). New `llm` extra
    in `pyproject.toml` (`anthropic`, `openai`).
  - `prompts.py`: `build_system_prompt(chunks)` — pure function encoding
    every voice/grounding guardrail; unit-tested as text (a unit test
    can't assert on real model output).
  - `streaming.py`: `stream_response(query, context, provider=None)` —
    the single entry point `generate_node` calls; an async generator, so
    nothing runs (including the network call) until the first token is
    requested — what lets `generate_node` isolate TTFT precisely.
  - `Settings` gained `llm_max_tokens` (default 400, a voice-UX cap, not
    primarily a cost control).
- **Standalone RAG pipeline** (`src/voice_rag/rag/`), independent of
  LiveKit/FastAPI/LangGraph:
  - Document parsing: `.txt`, `.md`, `.html` (stdlib), `.pdf` (`pypdf`,
    lazy import).
  - Chunking: `FixedSizeChunker` (sliding window + overlap) and
    `StructuralChunker` (Markdown heading-aware, with heading-path
    metadata; falls back to fixed-size for unstructured text or
    oversized sections).
  - Embeddings: `LocalHashingEmbeddingProvider` (deterministic, offline,
    default) and `OpenAIEmbeddingProvider` (real, lazy-imported).
  - Local vector storage: `LocalVectorStore` — brute-force cosine search,
    JSONL persistence (`save()`/`load()`), plus a `chunks()` accessor
    used to rebuild the sparse index on load.
  - Dense retrieval: `DenseRetriever` (sync + async), returning
    source-attributed, never-fabricated `RetrievedChunk`s.
  - **Sparse (BM25) retrieval**: `sparse_retriever.py:BM25Index` +
    `SparseRetriever` — pure Python, no `rank-bm25` dependency, shares a
    tokenizer (`tokenize.py`) with the local dense embedder.
  - **Hybrid retrieval**: `hybrid_retriever.py:HybridRetriever` — dense +
    sparse run concurrently (`asyncio.gather`) or sequentially, fused with
    Reciprocal Rank Fusion (not the alpha-weighted blend
    `RAG_HYBRID_ALPHA`/`docs/development/rag_development.md` sketch — see
    ADR 0002 for why), then deduplicated (`deduplicate`, Jaccard
    near-duplicate removal) and truncated to `top_k`.
  - **Metadata filtering**: `filtering.py:matches_filter`, shared by
    dense and sparse search, applied before ranking/truncation.
  - Retrieval configuration: `RagConfig` (chunking, embedding provider,
    `top_k`, `score_threshold`, BM25 `k1`/`b`, RRF `k`, hybrid candidate
    pool sizing, dedup threshold; `from_env()` support for all of it).
  - `RagPipeline` facade: `retrieve()`/`retrieve_sparse()`/`retrieve_hybrid()`
    (+ `aretrieve_*`) — `retrieve()` (dense) is unchanged from Phase 1,
    signature- and behavior-compatible. `ingest()` now feeds both the
    dense store and the sparse index from the same chunks.
    `rag/ingestion.py:ingest_documents()` unaffected.
  - `rag/retriever.py` — **the graph-integration seam, now filled in**:
    `RagRetriever` adapts `RagPipeline.aretrieve_reranked()` to the
    `Retriever` Protocol (`.to_state_chunk()` bridges `rag.types.RetrievedChunk`
    to `agents.state.RetrievedChunk`); `build_retriever(settings)` loads/
    ingests eagerly (never inside `retrieve_node`); `get_retriever()` is
    the `@lru_cache`d, process-wide instance `graph.py` calls, mirroring
    `get_settings()`'s own caching. `NotImplementedRetriever` is kept as
    an explicit placeholder, no longer the graph's default. See ADR 0004.
  - **Lexical reranking** (Phase 3 item, pulled forward standalone —
    same pattern as Phase 2's hybrid work): `reranker.py:lexical_score`
    (query-term coverage + heading-path coverage + phrase-match bonus,
    pure Python, no new dependency) + `rerank()` (pool-normalized blend
    with the original fused score) + `RerankingRetriever` (wraps
    `HybridRetriever`, widens the candidate pool before truncating to
    `top_k`). Exposed as `RagPipeline.retrieve_reranked()`/
    `aretrieve_reranked()`, additive alongside `retrieve()`/
    `retrieve_hybrid()` — see ADR 0003 for why lexical (not a
    cross-encoder) and the full before/after evaluation.

## What is intentionally not implemented yet

- ~~Real TTS provider~~ — **closed 2026-08-26** (`ROADMAP.md` Phase 12,
  `docs/adr/0012-cartesia-streaming-tts.md`): `src/voice_rag/voice/` no
  longer has any unwired provider slot — `Agent`/`AgentSession`, the
  LangGraph adapter, Deepgram Nova-3 STT, Silero VAD (Phase 10), and now
  Cartesia Sonic TTS (Phase 12) all exist and are wired by default in
  `entrypoint.py`. A live caller can now be heard *and* spoken to, at
  least in terms of wiring — see "no real provider credentials available"
  below for what's still unverified against a real call.
- **No real LiveKit server connection has ever been exercised** — every
  `tests/unit/voice/` test mocks `JobContext`/`AgentSession.start()`
  (ADR 0009 "Limits"). Same category of gap as the never-available real
  LLM API key (ADR 0005).
- **Voice-layer response streaming is word-chunked from a fully-buffered
  string, not truly incremental** — `voice/adapter.py:LangGraphLLMStream`
  chunks `generate_node`'s already-fully-buffered `response_text`
  (ADR 0005's still-open "incremental TTS hand-off" limitation, see
  below); the adapter's *interface* streams correctly, the underlying
  generation does not yet.
- **Qdrant-backed vector storage** — `LocalVectorStore` (brute-force,
  in-process) is the current backend for both dense and (via `BM25Index`)
  sparse; `Settings.vector_db_provider` (Qdrant/Pinecone/pgvector) is
  unaffected and still the target for real scale.
- **Real-provider LLM validation** — `generate_node`/`llm/streaming.py`
  are implemented (ADR 0005) and unit-tested against mocked providers,
  but no real `ANTHROPIC_API_KEY`/`OPENAI_API_KEY` has been available in
  any session so far, so real generation quality, real guardrail
  compliance, and real TTFT are all unverified — see ADR 0005 "Limits."
- **Incremental TTS hand-off** — `generate_node` fully buffers the LLM
  stream into `state["response_text"]` before returning. The voice loop
  now exists (`ROADMAP.md` Phase 9) and consumes it
  (`voice/adapter.py:LangGraphLLMStream`), but only after it's already
  fully buffered — chunked on whitespace for a streaming *interface*,
  not real incremental token hand-off. A real TTS integration will still
  need `stream_response()` wired more directly into `generate_node` (see
  ADR 0005/0009).
- **Per-claim grounding verification** — `response_is_grounded` is still
  a shallow heuristic (`bool(response_text)`), not a check that the
  specific generated claim is actually supported by the specific
  retrieved chunk; `docs/development/langgraph_development.md`'s stated
  "done" bar for this is not met yet (see ADR 0005 "Limits").
- **Real tool execution — partial** (updated 2026-08-25, `ROADMAP.md`
  Phase 8, `docs/adr/0008-tool-architecture.md`): `tool_node` now really
  executes two mock tools (`customer_lookup`, `order_status`); the
  remaining router-recognized TOOL intents (`cancel`/`book_schedule`/
  `update_account`) still get the original fixed "not able to do that
  yet" response — the *routing* decision for those was always real (ADR
  0006), the *action* still isn't built for them.
- **Tool slot extraction is a regex heuristic, not real NLU** —
  `tools/extraction.py` finds the first ID-shaped token in the
  transcript; no clarifying follow-up question, no spelled-out-number
  handling, no disambiguation between multiple candidate IDs in one
  utterance. A transcript with no ID-shaped token degrades to a fixed
  "I didn't catch an ID" response rather than asking a real follow-up
  question. See ADR 0008 "Limits."
- **Tool timeout/retry defaults are reasoned, not load-tested against a
  real backend** — 0.08s per-attempt timeout / 1 retry / 0.02s backoff
  fits comfortably inside the 200ms `tool_execution` budget (measured:
  p50 5.15ms, 0/200 breaches — `scripts/benchmark_tools.py`), but that's
  against the shipped tools' own simulated fixed-latency mock, not a
  real backend with real network variance — same category of
  unmeasured-against-reality gap ADR 0005 flags for real LLM TTFT.
- **Novel-topic FALLBACK recognition** — the Fast Router's FALLBACK route
  (ADR 0006) is deliberately a short, fixed pattern list; on the 80-item
  eval set it correctly recognized in-list topics but defaulted
  out-of-list novel out-of-scope questions to RAG 6 times out of 19
  FALLBACK-labeled items (63.2% accuracy on that route) — an honestly
  reported, open-ended gap, not a bug (see ADR 0006 "Limits").
- **L3 semantic cache precision is bounded, not high-confidence** — the
  dependency-free hashing embedder (same family as the router's own
  similarity tier) cannot reliably separate a `hard_negative` query pair
  (shares real vocabulary, asks a different question) from a true
  paraphrase; precision at the shipped threshold (0.46) is 0.700 on the
  40-pair eval set — no threshold in the sweep reached a conventional
  0.9 precision floor. A real embedding provider would fix this but
  can't fit the 5ms synchronous cache-lookup budget. See ADR 0007
  "Limits" — reported honestly, not hidden behind an aggregate hit rate.
- ~~L1 session cache's tool-output API has no writer yet~~ — **closed
  2026-08-25** (ADR 0008): `tool_node` now reads/writes it via
  `CacheManager.get_cached_tool_output()`/`cache_tool_output()` for both
  shipped mock tools.
- **No automatic cache invalidation on re-ingest** —
  `CacheManager.invalidate_namespace()` exists, but
  `scripts/ingest_docs.py` doesn't call it after re-ingesting a corpus;
  the 10-minute default TTL bounds staleness in the meantime, not an
  immediate invalidation.

This is by design — see `ROADMAP.md` Phase 0 vs. Phase 1/2/3/6/7/8/9 and
`docs/adr/0001-standalone-rag-foundation.md` /
`docs/adr/0002-hybrid-rrf-retrieval.md` /
`docs/adr/0003-lexical-reranking.md` /
`docs/adr/0004-wiring-retrieval-into-the-graph.md` /
`docs/adr/0005-streaming-llm-generation.md` /
`docs/adr/0006-fast-router.md` /
`docs/adr/0007-multi-tier-caching.md` /
`docs/adr/0008-tool-architecture.md` /
`docs/adr/0009-livekit-voice-layer.md` for why RAG was built standalone
ahead of the voice loop, how the core `retrieve -> generate` loop was
then closed, how routing was added in front of it, how caching was then
added in front of retrieval, how the TOOL route was then made real, and
how the voice orchestration layer was finally built around all of it.

## Validation results

Recorded this session (2026-08-29), voice-RAG integration verification
(`ROADMAP.md` Phase 13) — see
`docs/adr/0013-voice-rag-integration-verification.md` for the full
methodology:

- **Blocking-I/O audit**: every provider call on the critical path
  (`retrieve_node`, `generate_node`, `tool_node`) confirmed `async`;
  `run_turn()` calls `graph.ainvoke()`; no `time.sleep`/synchronous
  `requests`/`httpx` anywhere in `agents/`, `rag/`, `llm/`, `cache/`,
  `tools/`, `voice/`. The one file-I/O call in the codebase
  (`rag/vector_store.py`) confirmed to only run at `build_retriever()`
  construction time (once per process), never inside `retrieve_node` —
  re-verifying ADR 0004's original contract, not re-deciding it.
- **Isolation audit**: `grep -rn "^import livekit\|^from livekit" agents
  rag llm cache tools` — zero matches. `pytest tests/unit/test_graph.py
  tests/unit/{rag,llm,cache,tools} tests/integration/{rag,llm,cache,tools}`
  run standalone (no `tests/unit/voice/`): **352 passed, 7 skipped**,
  zero LiveKit involvement.
- **Telemetry gap found and closed**: `Stage.STT_FINAL_TRANSCRIPT`/
  `Stage.TTS_TTFB` were declared in `LatencyTracker`'s `Stage` enum but
  never actually measured — real STT/TTS latency only ever went through
  the separate `VoiceMetricsTracker`, with no correlation to the graph's
  own `router`/`retrieval`/`llm_ttft` numbers and no `total_response_ms`
  anywhere. `record_graph_latency()`/`total_response_summary()` (new)
  close this — one consolidated `voice_turn_latency_summary` log line per
  turn now carries all six of the task's named fields.
- `pytest tests/` before this session: 468 passed, 7 skipped. After:
  **477 passed, 7 skipped** — the same 468 unchanged, plus **9 new**
  across `test_metrics.py`, `test_adapter.py`, `test_entrypoint.py`.
  Zero modifications to any file under `agents/`, `rag/`, `cache/`,
  `tools/`, `llm/`.
- `ruff check`/`ruff format --check` on all new/changed files — clean.
  Two pre-existing findings surfaced when linting the whole repo
  (`utils/latency.py:89`, `main.py:32`) predate this session, outside
  every file this task touched — left untouched per the same scoping
  convention every prior ADR follows.
- **Simulated end-to-end run**, `scripts/benchmark_voice_integration.py
  --runs 60` (180 simulated turns, 60/route, against the real compiled
  graph + real fixture RAG corpus): `total_response_ms` p50 99.1ms, p95
  125.5ms, p99 133.3ms, max 138.9ms against the 500ms budget — **0/180
  breaches**. `retrieval_ms`/`tool_execution_ms` real and non-zero on
  their respective routes (~24ms / ~5ms, consistent with ADR 0004/0008's
  own prior numbers); `llm_ttft_ms` near-zero — expected, the in-process
  fake token stream has no network round-trip to measure (no real
  `ANTHROPIC_API_KEY`/`OPENAI_API_KEY` in this environment, same gap ADR
  0005 already reports); `stt_final_ms`/`tts_first_audio_ms` synthetic
  (no real Deepgram/Cartesia credentials in this environment).
- **Consolidated baseline** (`docs/benchmarks/latency_baseline_summary.md`):
  every prior phase's own measured p50/p95/p99 — router 0.0089/0.4415/
  0.6433ms, cache_lookup 0.1033/0.1404/0.1575ms, retrieval 35.5/39.7/
  46.0ms, tool_execution 5.15/5.18/5.19ms (all well within budget, 0
  breaches across every prior benchmark run) — in one table, alongside
  the new simulated `total_response_ms` numbers above and an explicit
  "STT/LLM TTFT/TTS never measured against a real provider" callout.
- **Decision: kept.** Open, honestly-flagged gaps (unchanged from prior
  ADRs, not closed by this phase): no real Deepgram/Anthropic-OpenAI/
  Cartesia credentials exercised in this environment (ADR 0005/0010/
  0012), no real LiveKit server round-trip ever exercised (ADR 0009),
  response generation still not truly incremental (ADR 0005/0009).

Recorded 2026-08-26, Cartesia Sonic streaming TTS
(`ROADMAP.md` Phase 12) — see `docs/adr/0012-cartesia-streaming-tts.md`
for the full methodology:

- `pytest tests/` before this session: 453 passed, 7 skipped. After:
  **468 passed, 7 skipped** — the same 453 unchanged (the task's explicit
  "ensure all 453 existing tests still pass" requirement, verified by
  running the full suite), plus **15 new** across `test_providers.py`,
  `test_metrics.py`, `test_session.py`, `test_entrypoint.py`,
  `test_agent.py`. Zero modifications to any file under `agents/`,
  `rag/`, `cache/`, `tools/`, `llm/` — and, notably, zero modifications
  to `voice/adapter.py`, confirming TTS wiring stayed entirely
  `Agent`-level.
- `ruff check`/`ruff format --check` on all new/changed files — clean.
  `mypy` still blocked by the same pre-existing numpy-stub mismatch
  (unrelated — confirmed by scoping the run to just the touched files).
- **New coverage against real plugin/SDK types**: `test_providers.py`
  mocks `cartesia.TTS` (the task's explicit ask) to assert the exact
  config passed (`model="sonic-3"`, `api_key`, conditional `voice`),
  unconfigured-returns-`None`-with-warning, and the cached-singleton
  contract. `test_entrypoint.py`/`test_agent.py` extend the existing
  STT/VAD wiring and LangGraph-handoff proofs to include a configured
  TTS; a new dedicated test proves barge-in cancellation still propagates
  cleanly out of an in-flight `LangGraphLLMStream` with TTS present on
  the same `Agent` — the task's "confirm interruption/cancellation logic
  applies to the audio stream" ask.
- **Manual verification**: read the installed `livekit-agents` 1.7.0
  source directly (not assumed) to confirm `SpeechHandle.interrupt()` ->
  `_cancel()` and `audio_output.clear_buffer()` are what actually halts
  TTS audio on a barge-in, and that `tts_node_ttfb` (`generation.py`,
  `time.perf_counter() - anchor`, seconds) is a real, precise per-turn
  signal delivered via the pre-existing `conversation_item_added` event.
- **Found and fixed**: `Settings.cartesia_model`'s Phase-0-era default
  (`"sonic-english"`) is not a valid model for the installed plugin;
  corrected to `"sonic-3"` (see ADR 0012 "Context"). `cartesia` (vendor
  SDK) was never actually installed in this environment either, same as
  `deepgram-sdk` before it.
- **Decision: kept.** Open, honestly-flagged gaps: no real Cartesia API
  key/network round-trip exercised in this environment; the "instantly
  halts the Cartesia stream" claim's downstream half (`audio_output.clear_buffer()`
  actually silencing real audio) is verified by SDK source inspection, not
  a live audio test; response generation is still not truly incremental
  (ADR 0005/0009's open limitation, unchanged by this phase). See "What
  is intentionally not implemented yet" above.

Recorded 2026-08-26, Deepgram Nova-3 STT + Silero VAD
(`ROADMAP.md` Phase 10) — see `docs/adr/0010-deepgram-stt-silero-vad.md`
for the full methodology:

- `pytest tests/` before this session: 427 passed, 7 skipped. After:
  **453 passed, 7 skipped** — the same 427 unchanged, plus **26 new**
  (`tests/unit/voice/test_providers.py`, new; additions to
  `test_config.py`, `test_metrics.py`, `test_session.py`,
  `test_entrypoint.py`, `test_agent.py`). Zero modifications to any file
  under `agents/`, `rag/`, `cache/`, `tools/`, `llm/`.
- `ruff check`/`ruff format --check` on all new/changed files — clean.
  `mypy` still blocked by the same pre-existing numpy-stub mismatch
  (unrelated — confirmed by scoping the run to just the touched files;
  the error originates in `numpy/__init__.pyi`, not any file this phase
  changed).
- **New coverage against real plugin/SDK types**: `test_providers.py`
  mocks `deepgram.STT`/`silero.VAD.load` (the task's explicit ask) to
  assert the exact low-latency config passed to each
  (`endpointing_ms=25`, `interim_results=True`,
  `min_silence_duration=0.35`, ...), plus one test against the real
  `silero.VAD.load()` (no network/credentials) proving those kwargs are
  actually valid, not just whatever a mock accepts.
  `test_entrypoint.py`/`test_agent.py` prove `entrypoint()` wires
  `get_stt()`/`get_vad()` into the started `Agent` and that a final
  transcript still reaches the real compiled graph through
  `agent.llm.chat()` with STT/VAD configured — the "LangGraph handoff"
  requirement, proven directly.
- **Manual verification**: `silero.VAD.load()` invoked directly (no
  mocking) in this environment — loads in ~36ms, fully offline, no
  network call.
- **Decision: kept.** Open, honestly-flagged gaps: TTS still unwired
  (`livekit-plugins-cartesia` needed, same fix Phase 10 applied to
  Deepgram/Silero); no real Deepgram API key has been available in any
  session so far, so real streaming STT quality/latency against
  Deepgram's actual service is unverified; VAD/endpointing tuning is
  reasoned from SDK docs, not load-tested against real call data. See
  "What is intentionally not implemented yet" above.

Recorded 2026-08-25, LiveKit voice layer (`ROADMAP.md`
Phase 9) — see `docs/adr/0009-livekit-voice-layer.md` for the full
methodology:

- `pytest tests/` before this session: 373 passed, 7 skipped. After:
  **427 passed, 7 skipped** — the same 373 (RAG/LangGraph/router/cache/
  tools/config/health) unchanged, plus **54 new** (`tests/unit/voice/`).
  Zero modifications to any file under `agents/`, `rag/`, `cache/`,
  `tools/`, `llm/` — the task's "ensure the existing LangGraph and RAG
  tests are completely unaffected" requirement, verified by running the
  full suite, not inferred from the design alone.
- `ruff check`/`ruff format --check` on all new/changed files — clean.
  `mypy` still blocked by the same pre-existing numpy-stub mismatch
  (confirmed unrelated by scoping the run to just `voice/` and the other
  touched files).
- **New coverage against real `livekit-agents` SDK types** (not fakes —
  only the actual network boundary, `JobContext`'s room connection and
  `AgentSession.start()`, is mocked): `test_adapter.py` (16, incl. two
  cancellation tests — one isolating the adapter, one through the real
  compiled graph with a real slow provider), `test_agent.py` (5),
  `test_config.py` (7), `test_metrics.py` (8), `test_session.py` (9,
  driving a real `AgentSession` via its own `.emit()` test surface),
  `test_entrypoint.py` (7), `test_worker.py` (1).
- **Dependency conflict found and resolved**: installing `livekit-agents`
  (never installed before this session) upgraded `openai` 1.109.1 ->
  2.54.0 transitively (`livekit-agents` hard-requires `openai<3,>=2`),
  conflicting with this project's `>=1.40,<2.0` pin. Verified
  source-compatible before bumping the pin (this project's two openai
  call sites unchanged in 2.x) — not assumed; the full pre-existing
  suite still passing after the bump is the actual proof.
- **Manual smoke test**: `LangGraphLLM.chat()` run against the real
  compiled graph for all three routes a caller could hit — FAST, RAG
  (unconfigured retrieval), TOOL (`order_status`) — each streamed the
  same response the underlying graph produces in `tests/unit/test_graph.py`,
  confirming the adapter composes correctly with every route the Fast
  Router (ADR 0006) can select.
- **Decision: kept.** Open, honestly-flagged gaps: no real STT/TTS/VAD
  provider wired (needs `livekit-plugins-deepgram`/
  `livekit-plugins-cartesia`, different packages than `pyproject.toml`'s
  `voice` extra has listed since Phase 0); no real LiveKit server
  connection ever exercised; response streaming is word-chunked from a
  fully-buffered string, inheriting ADR 0005's open limitation. See
  "What is intentionally not implemented yet" above.

Recorded 2026-08-25, tool architecture (`ROADMAP.md`
Phase 8) — see `docs/adr/0008-tool-architecture.md` for the full
methodology and numbers:

- `pytest tests/unit` (347 tests, incl. 69 new in `tests/unit/tools/` and
  7 net new/updated in `test_graph.py`) — **all pass**.
  `pytest tests/integration` (33 tests, incl. 7 new in
  `tests/integration/tools/`) — 26 pass, 7 skipped (unchanged,
  real-provider-gated).
- `ruff check` / `ruff format --check` on all new/changed files — clean
  (the same pre-existing `utils/latency.py` findings from prior sessions
  are untouched, per scope). `mypy` still blocked by the same
  pre-existing numpy-stub/`python_version` mismatch (unrelated to this
  session's files, confirmed by scoping the run to just the touched
  modules — the failure is in a third-party stub, not this repo's code).
- **Latency, `scripts/benchmark_tools.py`**: `tool_node()` via
  `LatencyTracker` against the new 200ms `tool_execution` budget, fresh
  session per call (every call a real execution, never an L1 cache hit),
  200 calls: **p50 5.15ms, 0/200 breaches** (~2.6% of budget). Raw
  `execute_tool()` in isolation (zero-latency test tool, no graph/node
  overhead): p50 **0.0154ms** — confirming the 5.15ms above is almost
  entirely the mock tools' own simulated 5ms backend latency, not
  framework overhead.
- **Strict timeout, measured end to end through the full compiled
  graph** (not just at the `execute_tool()` unit level): a tool that
  `asyncio.sleep(30.0)`s, invoked via `tool_node()`: **p50 ~181.8ms** —
  a 30-second hang cut to ~182ms, matching the worst-case timeout+retry
  arithmetic (2 × 80ms + 20ms backoff = 180ms) almost exactly.
- **Full-turn comparison**: FAST route p50 2.648ms vs. TOOL route
  (`order_status`) p50 9.385ms — the ~6.7ms gap is almost entirely the
  mock backend's own simulated latency plus router/logging overhead, not
  the timeout/retry machinery (which adds ~0.015ms on the happy path).
- **Decision: kept** — see ADR 0008's "Verdict." Open, honestly-flagged
  gaps: only 2 of the router's 4 TOOL intents have real tools; slot
  extraction is a regex heuristic, not real NLU; timeout/retry defaults
  are reasoned against a simulated-latency mock, not load-tested against
  a real backend. See "What is intentionally not implemented yet" above.

Recorded 2026-08-25, multi-tier caching (`ROADMAP.md`
Phase 7) — see `docs/adr/0007-multi-tier-caching.md` for the full
methodology and numbers:

- `pytest tests/unit` (271 tests, incl. 71 new in `tests/unit/cache/` and
  5 new in `test_graph.py`) — **all pass**. `pytest tests/integration`
  (26 tests, incl. 7 new in `tests/integration/cache/`) — 19 pass, 7
  skipped (unchanged, real-provider-gated).
- `ruff check` / `ruff format --check` on all new/changed files — clean
  (a handful of pre-existing findings in `utils/latency.py` predate this
  session and were left untouched, per scope).
- **Semantic threshold, `scripts/evaluate_cache_threshold.py`** (40
  labeled pairs, `tests/fixtures/cache_eval/`): swept 0.02–0.70 at
  256-dim (re-verified identical at 128/384/512-dim — no accuracy gain
  from a higher dimension on this vocabulary). Best-F1 threshold (0.18,
  precision 0.600) was **rejected**: 9/14 `hard_negative` pairs
  misclassify as hits there. **Shipped default: 0.46** — precision
  0.700, recall 0.438, F1 0.538; no threshold in the sweep reaches a
  conventional 0.9 precision floor, a structural limit of the
  dependency-free hashing embedder (honestly reported, not hidden — see
  ADR 0007 "Evaluation"/"Limits").
- **Latency, `scripts/benchmark_cache.py`** (`LatencyTracker` against
  the new 5ms `cache_lookup` budget, 300 calls, mixed L2/L3/miss
  workload, 55% hit rate): **p50 0.1033ms, 0/300 breaches** — ~2% of
  budget used. L3's brute-force scan is the real cost driver: linear in
  entries-per-namespace (~0.013ms/entry at 256-dim); at 256 entries, max
  latency (4.14ms) already used 83% of the budget with no headroom —
  this is what set `semantic_max_entries=128` (p99 2.185ms, >2x
  headroom), not a guess.
- **Decision: kept** — see ADR 0007's "Verdict." The one open risk
  (L3's bounded 0.700 precision) is flagged, not hidden; see "What is
  intentionally not implemented yet" above.

Recorded 2026-08-24, the Fast Router (`ROADMAP.md` Phase
6) — see `docs/adr/0006-fast-router.md` for the full methodology and
numbers:

- `pytest tests/unit` (207 tests, incl. 16 new in `test_router.py`, 6 new
  + 2 updated in `test_graph.py`'s router-dispatch/existing tests) — **all
  pass**.
- `pytest tests/integration` (19 tests, unchanged from the prior session)
  — 12 pass, 7 skipped (real-provider-gated, no key in this environment).
- `ruff check` / `ruff format --check` on all new/changed files — clean.
- Accuracy (`scripts/evaluate_router.py`, 80-item labeled eval set,
  `tests/fixtures/router_eval/`): **87.5% overall** — FAST 100%, RAG
  95.2%, TOOL 90.0%, FALLBACK 63.2% (an honestly-reported, open-ended gap:
  recognizing *novel* out-of-scope topics with a fixed pattern list isn't
  fully solvable, and the router's designed-in safe default sends most of
  those misses to RAG, not a wrong spoken answer). **False RAG rate:
  0.119. False TOOL rate: 0.017** — the metric the task called out as the
  costlier mistake (TOOL implies a side-effecting action once real
  tool-calling exists) came out strongest.
- The first evaluation run (before a fix) surfaced a real bug, not just a
  score: a 256-dim hashing-embedding similarity tier could spike a
  spuriously *confident* match from hash-collision noise alone, with zero
  real shared vocabulary (gibberish scoring 0.38 "confidence" against an
  unrelated TOOL example). Fixed with a token-overlap gate + a few
  heuristic pattern expansions; accuracy went 81.2% → 87.5%. See ADR 0006
  for the full before/after.
- Latency (`scripts/benchmark_router.py`, `LatencyTracker` against the
  new `router` stage, 200 calls): **p50 0.009ms against a 10ms budget,
  0/200 breaches** — ~0.09% of budget used. Full-turn comparison by
  route (this environment, no real retrieval/LLM backing) shows
  FAST/TOOL/FALLBACK already ~2.5x faster than RAG even before accounting
  for the ~35.5ms retrieval + up to 150ms LLM call those routes skip
  entirely once real providers are configured.
- **Decision: kept** — see ADR 0006's "Verdict" section.
- Phase 2 (`generate_node`/streaming LLM), Phase 3/4 (retrieval wiring,
  lexical reranking), and Phase 1/0 validation results from prior
  sessions still apply unchanged — see
  `docs/adr/0005-streaming-llm-generation.md` /
  `docs/adr/0004-wiring-retrieval-into-the-graph.md` /
  `docs/adr/0003-lexical-reranking.md` /
  `docs/adr/0002-hybrid-rrf-retrieval.md` /
  `docs/adr/0001-standalone-rag-foundation.md` / git history; not
  repeated here. `mypy src/voice_rag` still fails on the same
  pre-existing numpy-stub/`python_version` mismatch, untouched by this
  session's changes.

## Blockers

None. The mypy/numpy mismatch (ADR-adjacent, see Phase 1 validation) is
a flag for a maintainer decision, not a blocker.

## Next step

1. Decide the mypy `python_version` vs. `numpy` stub mismatch (carried
   over from the Phase 1 session, still unresolved).
2. Fix the committed `.venv`'s missing `pip`, or document the
   `get-pip.py` bootstrap in `AGENTS.md` setup steps (carried over).
3. Phase 1 per `ROADMAP.md`: the real-time voice loop (LiveKit + Deepgram
   + streaming LLM + Cartesia), independent of RAG, per its existing exit
   criteria.
4. Re-run `scripts/evaluate_retrieval.py` against a larger, more
   realistic corpus before treating hybrid or reranking as a settled win
   — the current 12-document eval set is small and already easy for
   dense-only; reranking's keyword-query MRR win is expected to
   generalize directionally but its magnitude is unverified past this
   scale (see ADR 0003 "Limits").
5. ~~If/when wiring RAG into `agents/graph.py`~~ — done this session
   (ADR 0004): `rag/retriever.py:RagRetriever`/`build_retriever`/
   `get_retriever`, `retrieve_node` real. Swap `LocalVectorStore` for
   Qdrant next, and re-measure whether `asyncio.gather` concurrency
   actually helps once retrieval is I/O-bound (still unverified — ADR
   0002/0004 both flag this as open).
6. Consider a semantic reranker (e.g. cross-encoder) only if/when a real
   embedding model replaces the local hashing embedder and the semantic
   MRR gap (ADR 0003: lexical reranking is a no-op on semantic-style
   queries by design) still matters after that swap — not before, per
   CLAUDE.md's "no dependency added to the hot path without a measured
   latency estimate."
7. ~~Wire `generate_node`/`llm/streaming.py`~~ — done this session (ADR
   0005): grounded streaming generation, guardrails in the system prompt,
   TTFT measured via `LatencyTracker`.
8. **Re-measure real provider TTFT with a real `ANTHROPIC_API_KEY`/
   `OPENAI_API_KEY`** — the load-bearing gap ADR 0005 flags: only this
   project's own harness overhead (0.007ms) was measurable without a key;
   the actual network+model round-trip against the 150ms budget is still
   unverified. Run `tests/integration/llm/test_llm_ttft_is_measured_against_the_budget`
   (or extend `scripts/benchmark_llm.py` to call a real provider) once a
   key is available, several times, and record the result.
9. Re-validate the "disable thinking on Sonnet 5 for TTFT" decision (ADR
   0005) against a real API call — it's a reasoned choice based on the
   model's documented default behavior, not a measured before/after in
   this environment.
10. Build the real-time voice loop (LiveKit + Deepgram + Cartesia, Phase
    1 per `ROADMAP.md`) so `generate_node`'s output actually reaches a
    caller — **transport fully done 2026-08-25/26** (Phase 9/10/12, ADR
    0009/0010/0012): the LiveKit `Agent`/`AgentSession` orchestration,
    LangGraph adapter, Deepgram STT, Silero VAD, and Cartesia TTS are all
    real and wired by default. Remaining: rework `generate_node` to hand
    `stream_response()` off incrementally to TTS instead of fully
    buffering into `response_text` (ADR 0005/0009 "Limits", still open —
    TTS now receives a word-chunked stream, not a token-by-token one).
11. If per-claim grounding verification becomes a priority (right now
    `response_is_grounded` is `bool(response_text)`, a shallow heuristic
    — ADR 0005 "Limits"), design it as its own feature (citation
    checking, entailment/similarity scoring, or a self-critique pass) —
    not a quick addition to `generate_node`.
12. ~~Implement the Fast Router~~ — done this session (ADR 0006):
    `agents/router.py`, `router_node` as the graph's new entry point,
    deterministic FAST/RAG/TOOL/FALLBACK dispatch, no LLM call.
13. Re-run `scripts/evaluate_router.py` against real call transcripts
    (once Phase 1's voice loop exists) — the 80-item eval set is small
    and, per ADR 0006, not a production-scale coverage claim; real
    caller phrasing will surface gaps this dataset doesn't.
14. If FALLBACK's novel-topic recognition (63.2% on the eval set, ADR
    0006 "Limits") becomes a priority, don't chase it by endlessly adding
    patterns to the fixed FALLBACK list — that's the exact overfitting
    trap ADR 0006 explicitly declined to fall into. A higher-dimension
    embedding or a small trained classifier for that specific tier would
    be the more principled next step, at a latency cost worth measuring
    first.
15. ~~Build the real tool-calling nodes behind `Route.TOOL`~~ — **done
    2026-08-25** (ADR 0008), for two intents: `customer_lookup`/
    `order_status`, wired into `cache/session_cache.py`'s L1 tool-output
    API as planned. `cancel`/`book_schedule`/`update_account` still get
    the original stub — see item 20 below.
16. ~~Implement multi-tier caching~~ — done this session (ADR 0007):
    `cache/` (L1 session, L2 exact-match, L3 semantic), wired as a
    pre-retrieval short-circuit on the RAG route.
17. If L3 semantic-cache precision (0.700 at the shipped threshold, ADR
    0007 "Limits") becomes a priority, don't chase it by lowering the
    threshold further — that trades away the precision the threshold
    sweep was chosen to protect (the router's FALLBACK lesson, ADR
    0006, applies here too: don't overfit a fixed-instrument threshold
    to one eval set). A real embedding provider
    (`CACHE_SEMANTIC_EMBEDDING_PROVIDER=openai`) or a design change
    (verify an L3 hit against a cheap grounding check before serving it)
    are the more principled next steps, both at a latency cost worth
    measuring against the 5ms budget first.
18. Wire `CacheManager.invalidate_namespace()` into
    `scripts/ingest_docs.py` so re-ingesting a tenant's knowledge base
    invalidates that namespace's cache immediately, instead of relying
    on the 10-minute TTL to eventually catch up (ADR 0007 "Limits").
19. Re-run `scripts/evaluate_cache_threshold.py` against a larger/harder
    labeled dataset before treating 0.46/0.700-precision as a settled
    number — 40 pairs is small, same caveat every other eval dataset in
    this project carries (ADR 0002/0003/0006).
20. Build real tools for the remaining router-recognized TOOL intents
    (`cancel`, `book_schedule`, `update_account`, `agents/router.py`) —
    same `tools/base.py:Tool` Protocol `customer_lookup`/`order_status`
    already implement (ADR 0008); `tool_node` needs no changes to
    support them, only registering them in `registry.py:build_tool_registry()`.
21. If tool-selection accuracy becomes a priority once a third/fourth
    tool exists, don't just keep expanding `trigger_keywords` sets —
    that's the same overfitting-to-one-instrument trap ADR 0006/0007
    already flagged for the router's FALLBACK list and the cache's L3
    threshold. Real intent classification (a small trained model, or an
    LLM-based classifier if the latency budget allows) would be the more
    principled next step once keyword overlap stops being unambiguous.
22. Improve tool slot extraction beyond the current regex heuristic
    (`tools/extraction.py`) — real spelled-out-number handling, a
    clarifying follow-up question when no ID is found instead of a flat
    "I didn't catch an ID," and disambiguation when multiple candidate
    IDs appear in one utterance (ADR 0008 "Limits"). A real dialogue-
    state/slot-filling feature, not a quick fix to `tool_node`.
23. Load-test tool timeout/retry defaults (0.08s timeout / 1 retry /
    0.02s backoff) against a real backend with real network variance,
    not just the shipped tools' simulated fixed-latency mock (ADR 0008
    "Limits") — same category of gap ADR 0005 flags for real LLM TTFT.
24. ~~Build the LiveKit `Agent`/`AgentSession` orchestration layer~~ —
    **done 2026-08-25** (ADR 0009): `voice/` — entry point, connection
    lifecycle, barge-in config + proven cancellation safety, lifecycle-
    event logging/metrics, and the `LangGraphLLM` adapter. ~~Wire real
    STT/TTS next~~ — **fully done**: STT+VAD 2026-08-26 (ADR 0010,
    Deepgram Nova-3 + Silero VAD), TTS 2026-08-26 (ADR 0012, Cartesia
    Sonic) — `voice/providers.py`, all three wired into
    `voice/agent.py:build_agent(stt=..., vad=..., tts=...)` via
    `entrypoint.py`. No unwired provider slot remains.
25. Add a `tests/integration/voice/` tier (ADR 0009 flagged this as
    deferred, not skipped) — the real provider boundary `llm/`'s
    integration tier already separates out for Anthropic/OpenAI doesn't
    exist for voice yet, since there's no real provider call to gate on.
    (STT/VAD/TTS all now have *unit* coverage against real plugin
    construction, ADR 0010/0012 — this item is about a real Deepgram/
    Cartesia/LiveKit network call, still ungated on any key in this
    environment.)
26. Rework `generate_node`/`llm/streaming.py` to hand `stream_response()`
    off incrementally rather than fully buffering into `response_text`
    (ADR 0005 "Limits," restated by ADR 0009: `voice/adapter.py`'s
    word-chunking is a streaming *interface*, not real incremental
    generation, and can't become one without this graph-side change).
27. Get a real LiveKit server connection exercised at least once (even a
    local `livekit-server` instance) — every `tests/unit/voice/` test
    mocks `JobContext`/`AgentSession.start()`; nothing in this project
    has verified `entrypoint.py`'s connection lifecycle against a real
    room yet (ADR 0009 "Limits").
28. Load-test/empirically tune `VoiceConfig`'s barge-in/endpointing/VAD
    defaults (currently the SDK's own documented defaults, plus ADR
    0010's directed-but-untested low-latency lowerings, not real call
    data) once real call traffic exists — same "reasoned, not
    load-tested" category as item 23 above and ADR 0005's LLM TTFT gap.
29. ~~Wire real TTS (Cartesia)~~ — **done 2026-08-26** (ADR 0012):
    `providers.py:build_tts()`/`get_tts()`, the same factory-plus-cache
    shape `build_stt()`/`build_vad()` already established. This closes
    ADR 0009's original "no STT/TTS/VAD provider is wired" gap entirely.
30. Get a real Deepgram API key into this environment at least once and
    exercise a real streaming STT session end to end — `providers.py`'s
    configuration is verified against the real plugin's constructor
    signature (ADR 0010), but no real Deepgram network round-trip has
    ever been exercised, the same category of gap ADR 0005 flags for a
    real LLM API key and ADR 0009 flags for a real LiveKit server
    connection.
31. Get a real Cartesia API key into this environment at least once and
    exercise a real streaming TTS session end to end, including a real
    barge-in mid-playback — `providers.py:build_tts()`'s configuration is
    verified against the real plugin's constructor signature (ADR 0012),
    and the cancellation *upstream* of TTS is proven with a real test,
    but `audio_output.clear_buffer()` actually silencing real Cartesia
    audio has never been exercised (ADR 0012 "Limits").
32. Compare Cartesia's `TTSModels` options (`"sonic"`/`"sonic-2"`/
    `"sonic-lite"`/`"sonic-preview"`/`"sonic-turbo"`/`"sonic-3"`, ADR
    0012) against each other once a real API key exists — `"sonic-3"`
    was chosen only because it's the SDK's own default and the first
    valid replacement for Phase 0's invalid `"sonic-english"` guess, not
    because it was measured against the alternatives for latency/quality/
    cost on this project's own traffic.
33. ~~Verify end-to-end voice-RAG integration and telemetry~~ — **done
    2026-08-29** (`ROADMAP.md` Phase 13, ADR 0013): no blocking I/O on
    the critical path, RAG/LangGraph tests proven isolated from LiveKit,
    and the `stt_final_ms`/`router_ms`/`retrieval_ms`/`llm_ttft_ms`/
    `tts_first_audio_ms`/`total_response_ms` telemetry gap found and
    closed (`VoiceMetricsTracker.record_graph_latency()`/
    `total_response_summary()`). **The single next step that would
    complete this table for real**: once real Deepgram/Anthropic-OpenAI/
    Cartesia credentials exist in this environment (items 30/31/8 above),
    re-run a variant of `scripts/benchmark_voice_integration.py` through
    an actual `LiveKit`/`AgentSession` call (not this script's direct
    `run_turn()` bypass) to replace every simulated/unmeasured row in
    `docs/benchmarks/latency_baseline_summary.md` with a real one.
