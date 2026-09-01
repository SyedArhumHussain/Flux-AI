# Changelog

Format loosely follows [Keep a Changelog](https://keepachangelog.com/).
Dates are ISO 8601.

## [Unreleased]

### Added — Voice-RAG integration verification (2026-08-29)

- Verification pass (no unwired component remained — ADR 0009/0010/0012
  already closed those gaps): confirmed no blocking synchronous call
  exists anywhere on the critical path (`agents/`, `rag/`, `llm/`,
  `cache/`, `tools/`, `voice/` all reviewed); confirmed RAG/LangGraph/
  cache/tools tests stay isolated from LiveKit (no `import livekit`
  outside `voice/`, proven by running those suites standalone: 352
  passed, 7 skipped).
- **Found and fixed**: `stt_final_ms`/`tts_first_audio_ms` were never
  actually captured by `LatencyTracker` (`Stage.STT_FINAL_TRANSCRIPT`/
  `Stage.TTS_TTFB` were declared but unused — real STT/TTS latency only
  ever went through the separate `VoiceMetricsTracker`), and no
  `total_response_ms` existed anywhere.
- `voice/metrics.py:VoiceMetricsTracker` gains `record_graph_latency()`/
  `total_response_summary()` — correlates the graph's own `latency_ms`
  (router/cache_lookup/retrieval/llm_ttft/tool_execution) with STT/TTS
  into one consolidated `voice_turn_latency_summary` log line per turn,
  carrying all six of `stt_final_ms`/`router_ms`/`retrieval_ms`/
  `llm_ttft_ms`/`tts_first_audio_ms`/`total_response_ms`, checked against
  the 500ms `total_ttfa_target` budget.
- `metrics_tracker` threaded through `voice/adapter.py:LangGraphLLM`/
  `LangGraphLLMStream` and `voice/agent.py:build_agent()`, wired from
  `entrypoint.py`'s existing tracker instance — `None`-able like `stt`/
  `tts`/`vad`, zero effect on `agents/graph.py`.
- New `scripts/benchmark_voice_integration.py` — simulated end-to-end run
  through the real compiled graph + real fixture RAG corpus across all
  three routes (FAST/RAG/TOOL), feeding the real consolidation path.
- New `docs/benchmarks/latency_baseline_summary.md` — consolidates every
  prior phase's own measured p50/p95/p99 into one table, honestly marking
  which stages (STT/LLM TTFT/TTS) have never been measured against a real
  provider.
- 9 new tests across `test_metrics.py`/`test_adapter.py`/
  `test_entrypoint.py`. Full suite: 468 → 477 passed, 7 skipped
  unchanged, zero modifications to any pre-existing test and zero
  modifications to `agents/`, `rag/`, `cache/`, `tools/`, `llm/`.
- **Decision: kept** — see `docs/adr/0013-voice-rag-integration-verification.md`.

### Added — Cartesia Sonic streaming TTS (2026-08-26)

- `src/voice_rag/voice/providers.py`: `build_tts()`/`get_tts()` (Cartesia
  Sonic), same factory-plus-cache shape as `build_stt()`/`build_vad()`.
  `entrypoint.py` now passes `get_tts()` into `build_agent(tts=...)`
  alongside `get_stt()`/`get_vad()`. `None`-able (explicitly logged), not
  a crash, when `CARTESIA_API_KEY` is unset.
- LLM → TTS piping and barge-in TTS cancellation needed zero new code:
  confirmed by reading the installed `livekit-agents` SDK
  (`SpeechHandle.interrupt()` → `_cancel()` + `audio_output.clear_buffer()`)
  that `AgentSession` already owns both. `voice/adapter.py` untouched by
  this phase — verified by a zero-diff run. New test proves
  `asyncio.CancelledError` still propagates cleanly out of an in-flight
  `LangGraphLLMStream` with a (mocked) TTS configured on the same `Agent`.
- `voice/metrics.py:VoiceMetricsTracker.on_conversation_item_added()`/
  `tts_summary()` — real TTS first-audio latency per turn, read directly
  off `AgentSession`'s own `tts_node_ttfb` metric (a precise SDK-native
  signal, not derived), logged against an 80ms budget with a breach
  warning, rolled into session-close/shutdown-summary log lines.
- `pyproject.toml`: `cartesia` (vendor SDK, never actually installed)
  removed from the `voice` extra; `livekit-plugins-cartesia`
  (`>=1.5,<2.0`) added.
- **Found and fixed**: `Settings.cartesia_model` defaulted to the invalid
  `"sonic-english"` (a Phase 0 guess predating the plugin ever being
  installed); corrected to `"sonic-3"` (also the SDK's own default,
  confirmed valid against the installed `TTSModels` literal) in
  `Settings`, `.env.example`, and the `rag_eval` fixture doc.
- 15 new tests across `test_providers.py`/`test_metrics.py`/
  `test_session.py`/`test_entrypoint.py`/`test_agent.py`. Full suite:
  453 → 468 passed, 7 skipped unchanged, zero modifications to any
  pre-existing test and zero modifications to `voice/adapter.py`.
- **Decision: kept**, with "no real Cartesia API key/network round-trip
  exercised, TTS-halting-real-audio verified by SDK source inspection
  only (not a live audio test)" explicitly reported as open. See
  `docs/adr/0012-cartesia-streaming-tts.md`.

### Added — Deepgram Nova-3 STT + Silero VAD (2026-08-26)

- `src/voice_rag/voice/providers.py` (new): `build_stt()`/`get_stt()`
  (Deepgram Nova-3) and `build_vad()`/`get_vad()` (Silero) — mirrors
  `rag/retriever.py`'s factory-plus-cache pair. Both `None`-able
  (explicitly logged), not a crash, when unconfigured/failed, matching
  `agent.py:build_agent()`'s pre-existing `stt`/`tts`/`vad` contract.
  `entrypoint.py` now passes `get_stt()`/`get_vad()` into
  `build_agent()`'s existing injection points; `tts` still `None`.
- Low-latency turn detection, each change named and justified
  individually: `deepgram.STT(endpointing_ms=25, interim_results=True,
  ...)`; new `VoiceConfig.vad_*` fields (`vad_min_silence_duration_seconds`
  0.55s SDK default -> 0.35s); `endpointing_min_delay_seconds` 0.5s ->
  0.3s. `turn_detection` stays `"stt"` — a deliberate non-change.
- `voice/metrics.py:VoiceMetricsTracker.on_user_input_transcribed()`/
  `stt_summary()` — real first-partial -> final-transcript STT latency
  per turn, logged against a 150ms budget with a breach warning, rolled
  into session-close/shutdown-summary log lines. `summary()`/
  `stt_summary()` now share one `_rollup()` helper.
- `pyproject.toml`: `deepgram-sdk` (wrong package family, per ADR 0009's
  own finding) removed from the `voice` extra;
  `livekit-plugins-deepgram`/`livekit-plugins-silero` (`>=1.5,<2.0`)
  added. `cartesia` (TTS, same gap) left untouched.
- 26 new tests (`tests/unit/voice/test_providers.py`, new; additions
  across `test_config.py`/`test_metrics.py`/`test_session.py`/
  `test_entrypoint.py`/`test_agent.py`), including one proving the
  LangGraph handoff (`agent.llm.chat()` -> real compiled graph) is
  unaffected by real STT/VAD configuration. Full suite: 427 -> 453
  passed, 7 skipped unchanged, zero modifications to any pre-existing
  test.
- **Decision: kept**, with "TTS still unwired, no real Deepgram API
  key/network round-trip exercised, VAD/endpointing tuning not
  load-tested" explicitly reported as open. See
  `docs/adr/0010-deepgram-stt-silero-vad.md`.

### Added — LiveKit voice layer, decoupled from LangGraph (2026-08-25)

- `src/voice_rag/voice/` (rebuilt; the Phase 0 `pipeline.py` stub is
  removed, superseded): `config.py:VoiceConfig` (barge-in/endpointing/
  turn-detection tunables, `from_env()`); `adapter.py` — the *only*
  module importing both `livekit.agents` and `voice_rag.agents.graph`:
  `run_turn()` (plain Python, calls `compile_graph().ainvoke()`),
  `LangGraphLLM`/`LangGraphLLMStream` (a custom `livekit.agents.llm.LLM`
  plugin — `AgentSession` treats it exactly like an Anthropic/OpenAI
  plugin; streams `response_text` word-chunked); `agent.py:build_agent()`
  (the `Agent` persona, `llm` always `LangGraphLLM`, `stt`/`tts`/`vad`
  injectable and explicitly logged when unconfigured); `session.py` —
  `VoiceSession` (thin data holder, extended) + `build_agent_session()`
  (`VoiceConfig` -> `AgentSession(turn_handling=...)`, the current
  non-deprecated 1.x barge-in API) + `register_event_handlers()` (5
  lifecycle events -> structured logs + metrics); `metrics.py:VoiceMetricsTracker`
  (turn-level latency from `agent_state_changed`'s `thinking -> speaking`
  transition); `entrypoint.py:entrypoint()` (connection lifecycle) +
  `worker.py:main()` (the worker process entry point).
- `pyproject.toml`: `livekit-agents` pin corrected `>=0.11,<1.0` ->
  `>=1.5,<2.0` (installed and tested at 1.7.0; the Phase 0 pin predated
  the package ever being installed, written against a since-outdated
  API). `openai` bumped `>=1.40,<2.0` -> `>=2.0,<3.0` in the `llm`/`rag`
  extras — `livekit-agents` hard-requires `openai<3,>=2` transitively,
  a real conflict resolved by verifying source compatibility first (this
  project's two `openai` call sites unchanged in 2.x), not assumed.
- `tests/unit/voice/` (54 new tests: `test_adapter.py`,
  `test_agent.py`, `test_config.py`, `test_metrics.py`, `test_session.py`,
  `test_entrypoint.py`, `test_worker.py`) — against **real**
  `livekit-agents` SDK types, only the actual network boundary
  (`JobContext`, `AgentSession.start()`) mocked. Zero changes to any
  pre-existing test.
- `docs/adr/0009-livekit-voice-layer.md`; `docs/development/voice_development.md`
  rewritten against the real, installed SDK (corrects the Phase 0
  version, which was written against `livekit-agents` 0.x before the
  package was ever installed); `ROADMAP.md` gained a Phase 9 section
  (this session's own label — the work itself is Phase 1's "LiveKit room
  join, audio in/out, agent worker process" item, done last instead of
  first) with Phase 1's checkboxes updated to match; `tests/integration/README.md`
  corrected (was stale — missing `cache`/`llm`/`tools` sections, and
  described LiveKit/Deepgram/Cartesia integration coverage that still
  doesn't exist).

### Notes

- **Decoupling, verified not just designed**: `agents/graph.py` (and
  everything it calls) needed zero changes — confirmed by running the
  full pre-existing test suite (373 tests) after adding the entire
  voice layer and finding it unchanged, not by reasoning about the file
  layout alone.
- **A real architecture correction, found by installing the SDK instead
  of trusting the Phase 0 design doc**: `livekit-agents` 1.x's
  `Agent`/`AgentSession` already owns turn detection, barge-in
  cancellation, and STT interim/final handling internally — the Phase 0
  doc's hand-rolled-cancellation design was written against the older
  0.x `VoicePipelineAgent` API, before 1.x existed to inspect. Also
  found: `AgentSession`'s flat `allow_interruptions=`/
  `min_interruption_duration=` kwargs are deprecated in favor of
  `turn_handling=TurnHandlingOptions(...)` — confirmed by constructing a
  session both ways and checking for the warning, not assumed from
  documentation.
- **Barge-in safety, proven not asserted**: `asyncio.CancelledError` is
  `BaseException`, not `Exception`, so it already propagates cleanly
  through every one of `agents/graph.py`'s `except Exception:` fail-soft
  nodes without special handling in the adapter. A dedicated test
  cancels an in-flight turn mid-flight through the *real* compiled graph
  (real `retrieve_node`/`generate_node`, a real slow provider) and
  confirms the cancellation reaches the caller.
- **Real gap found and left open, not hidden**: `pyproject.toml`'s
  `voice` extra has listed `deepgram-sdk`/`cartesia` (the vendor SDKs)
  since Phase 0 — but LiveKit's plugin architecture needs
  `livekit-plugins-deepgram`/`livekit-plugins-cartesia` (different
  packages) to actually wire STT/TTS into `AgentSession`. Not added this
  session (that code isn't being written yet); flagged in ADR 0009
  "Limits" and `PROJECT_STATUS.md`'s "Next step" instead.
- **Decision: kept**, with "no real STT/TTS/VAD provider, no real
  LiveKit server round-trip, response streaming still word-chunked from
  a fully-buffered string" explicitly reported as open, same honesty
  standard every prior ADR in this project has held to.

### Added — Tool architecture, real TOOL-route execution (2026-08-25)

- `src/voice_rag/tools/` (new package): `base.py:Tool` (structural
  `Protocol`, same family as `Retriever`/`EmbeddingProvider`/
  `StreamingLLMProvider`); `types.py` (`ToolResult`, `TransientToolError`,
  `ToolExecutionOutcome`, `BaseToolInput`); `execution.py:execute_tool()`
  — this codebase's first hard-timeout mechanism (`asyncio.wait_for` per
  attempt, cancels rather than just logging a breach), bounded
  exponential-backoff retry on transient failures/timeouts only (any
  other exception is permanent, not retried), structured key=value
  logging at every attempt, never raises; `registry.py:ToolRegistry` +
  `build_tool_registry()`/`get_tool_registry()` (mirrors
  `rag/retriever.py`'s factory-plus-cache pair) — standalone, keyword-
  overlap tool selection (reuses `rag/tokenize.py`), independent of
  `agents/router.py`'s own pattern tags; `config.py:ToolConfig`
  (timeout/retry policy, `from_env()`); `extraction.py` (shared regex
  ID-extraction helper); `customer_lookup.py`/`order_status.py` — the
  two shipped mock tools, typed `field_validator`-enforced Pydantic
  inputs, in-memory mock backends, `simulated_latency_seconds`/
  `fail_next_n_calls` test-hook constructor knobs.
- `src/voice_rag/agents/graph.py`: `tool_node` real — select a tool via
  `ToolRegistry.select_for_query()`, extract + validate typed input,
  check the L1 session cache for a recent identical call
  (`cache/session_cache.py`'s tool-output tier, via two new
  `CacheManager` wrappers), execute under `execute_tool()` plus an outer
  `asyncio.wait_for` safety net measured against a new `tool_execution`
  `LatencyTracker` stage. Every failure path (no tool matched, invalid
  input, timeout, exhausted retries) returns a fixed, non-fabricated
  fallback — never raises into the graph. Graph topology unchanged;
  `tool` still edges straight to `END`.
- `src/voice_rag/agents/state.py`: `AgentState` gained `tool_name`/
  `tool_success` (diagnostic, same pattern as `cache_hit`/`cache_tier`).
- `src/voice_rag/cache/manager.py`: `CacheManager` gained
  `get_cached_tool_output()`/`cache_tool_output()` — closes the gap ADR
  0007 flagged ("tool-output API has no writer yet").
- `src/voice_rag/config.py` / `src/voice_rag/utils/latency.py`: new
  `tool_execution` latency budget stage (200ms; `Stage.TOOL_EXECUTION`)
  — an independent budget, not carved from the RAG path's (TOOL is
  mutually exclusive with it), sized from `ToolConfig`'s own worst-case
  timeout/retry arithmetic (0.18s). New `Settings.tool_*` fields
  (timeout/retry/backoff/overall-timeout). `configs/latency_budgets.yaml`/
  `.env.example` updated to match.
- `tests/unit/tools/` (69 new tests: input validation, extraction,
  registry selection, `execute_tool()` timeout/retry/permanent-vs-
  transient behavior, both tools' `run()`/`render()`);
  `tests/unit/test_graph.py` (9 new/updated tool-route tests, including
  a real `asyncio.sleep(10)` hanging-tool test proving the timeout cuts
  it off end to end); `tests/integration/tools/` (7 new tests: real
  multi-turn sessions, real L1 cache reuse and per-session isolation, a
  real transient-failure-then-recovery via the shipped tools' own
  fail-injection hook, concurrent `asyncio.gather`ed turns).
- `scripts/benchmark_tools.py` (`LatencyTracker`-based `tool_node()`
  latency, raw `execute_tool()` overhead in isolation, a real
  hanging-tool timeout measurement through the full graph, TOOL-vs-FAST
  full-turn comparison).
- `docs/adr/0008-tool-architecture.md`; `ROADMAP.md` gained a new
  Phase 8 section (not previously in the file — pulled forward the same
  way Phase 6/7 were pulled forward ahead of Phase 5).

### Notes

- **`response_is_grounded` semantics, decided deliberately**: `True`
  whenever a tool's backend was genuinely consulted, whether or not a
  record was found — "no such order exists" is exactly as grounded an
  answer as "here's your order," since a real lookup produced it. Only
  the failure paths (no tool matched, bad input, backend unreachable)
  are ungrounded. Caught and fixed during implementation: an earlier
  version tied this to `ToolResult.found` instead of execution success,
  which would have marked every legitimate "not found" answer as
  ungrounded.
- **Timeout, measured not assumed**: a tool that `asyncio.sleep(30.0)`s,
  run through the full compiled graph (not just `execute_tool()` in
  isolation), is cut off at **p50 ~181.8ms** — matching the worst-case
  timeout+retry arithmetic (2×80ms + 20ms backoff = 180ms) almost
  exactly.
- **Latency, measured**: `tool_node()` p50 **5.15ms** against the new
  200ms budget, **0/200 breaches** (~2.6% of budget) — almost entirely
  the mock tools' own simulated 5ms backend latency, not framework
  overhead (`execute_tool()` alone measures p50 0.0154ms).
- **Decision: kept**, with two intents left unbuilt
  (`cancel`/`book_schedule`/`update_account`) and slot extraction's
  regex-heuristic nature explicitly flagged rather than presented as
  real NLU — see ADR 0008 "Limits."

### Added — Multi-tier caching, pre-retrieval short-circuit (2026-08-25)

- `src/voice_rag/cache/` (new package): `session_cache.py` (L1 — per-
  `(namespace, session_id)` recent turns + tool outputs, TTL'd/bounded),
  `response_cache.py` (L2 — exact-match, normalized-query hash key,
  TTL'd, LRU-evicted), `semantic_cache.py` (L3 — embedding-similarity
  match reusing `rag/embeddings.py`'s `EmbeddingProvider`, per-namespace
  TTL/LRU-bounded scan), `manager.py` (`CacheManager`:
  `lookup_response()` L2-then-L3, `store_response()` grounded-only,
  `record_turn()`, invalidation, per-tier metrics —
  `build_cache_manager()`/`get_cache_manager()` mirror
  `rag/retriever.py`'s factory-plus-`@lru_cache` pair), `config.py`
  (`CacheConfig`, `from_env()`, mirrors `rag/config.py:RagConfig`),
  `types.py` (`CachedResponse`, `CacheMetrics`, `CacheLookupResult`).
- `src/voice_rag/agents/graph.py`: new `cache_lookup`/`cache_store`
  nodes, RAG route only, between `router` and `retrieve`/after
  `generate`. A cache hit skips `retrieve_node`/`generate_node` entirely
  — proven by tests, not just designed that way, same contract ADR 0006
  established for FAST/TOOL/FALLBACK. `cache_store_node` only writes
  L2/L3 for grounded responses.
- `src/voice_rag/agents/state.py`: `AgentState` gained `namespace`
  (input, tenant/namespace isolation), `cache_hit`/`cache_tier`
  (diagnostic).
- `src/voice_rag/config.py` / `src/voice_rag/utils/latency.py`: new
  `cache_lookup` latency budget stage (5ms; `Stage.CACHE_LOOKUP`);
  `retrieval`'s budget trimmed 110ms→105ms to make room without
  changing `total_ttfa_ms`, same move ADR 0006 made for `router`'s 10ms.
  `configs/latency_budgets.yaml`/`.env.example` updated to match, plus
  new `CACHE_*` settings for all three tiers.
- `tests/fixtures/cache_eval/queries.py` (40 labeled pairs: paraphrase /
  hard_negative / unrelated); `scripts/evaluate_cache_threshold.py`
  (precision/recall/F1 threshold sweep — chose the L3 similarity
  threshold empirically); `scripts/benchmark_cache.py`
  (`LatencyTracker`-based `cache_lookup_node()` latency, per-tier raw
  latency, L3 scan cost at scale).
- `tests/unit/cache/` (71 new tests); `tests/unit/test_graph.py` (5 new
  cache-dispatch tests + 1 updated existing test);
  `tests/integration/cache/test_cache_integration.py` (7 new tests, real
  TTL wall-clock expiration, real multi-turn metrics, no mocked cache).
- `docs/adr/0007-multi-tier-caching.md`; `ROADMAP.md` gained a new
  Phase 7 section (not previously in the file — pulled forward the same
  way Phase 6 was pulled forward ahead of Phase 5).

### Notes

- **Threshold chosen empirically, and the "obvious" choice rejected on
  purpose**: the sweep's best-F1 threshold (0.18, precision 0.600)
  misclassified 9 of 14 `hard_negative` pairs as hits — unacceptable
  given CLAUDE.md rule 4 (a false cache hit serves a wrong answer
  verbatim, not just a wasted retrieval call). Shipped default: **0.46**
  (precision 0.700, recall 0.438) — the most permissive threshold in the
  sweep's best-reasonable-precision plateau, not the highest-F1 one.
- **Honestly reported limit**: no threshold in the 40-pair sweep reached
  a conventional 0.9 precision floor — the dependency-free hashing
  embedder (same family as `agents/router.py`'s own similarity tier)
  cannot separate "shares real vocabulary, different question" from a
  true paraphrase. A real embedding provider would fix this but can't
  fit the 5ms synchronous `cache_lookup` budget; not adopted here. See
  ADR 0007 "Limits."
- **Latency, measured**: `cache_lookup_node()` p50 **0.1033ms** against
  the new 5ms budget, **0/300 breaches**, under a realistic mixed L2/
  L3/miss workload (55% hit rate). L3's brute-force scan is the real
  cost driver — linear in entries-per-namespace (~0.013ms/entry at
  256-dim); measuring this (not guessing) is what set
  `semantic_max_entries=128` (max latency 2.29ms) instead of the
  naively-reused 256 (max latency already 83% of budget with zero
  headroom).
- **Decision: kept**, with the L3 precision ceiling explicitly flagged
  as a real, bounded risk rather than hidden behind an aggregate hit
  rate — the same honesty standard ADR 0006 held FALLBACK's 63.2%
  accuracy to.

### Added — Fast Router, `agents/graph.py`'s new entry node (2026-08-24)

- `src/voice_rag/agents/router.py`: `Route` enum (FAST/RAG/TOOL/FALLBACK);
  `classify_by_heuristic()` (regex/keyword, sub-microsecond, whole-
  utterance FAST patterns + substring TOOL/FALLBACK patterns);
  `classify_by_similarity()` (cosine similarity against canonical
  per-route examples via a dedicated 256-dim `LocalHashingEmbeddingProvider`,
  with a token-overlap gate against spurious hash-collision matches);
  `route_query()` orchestrates both tiers — no LLM call anywhere, fully
  deterministic.
- `src/voice_rag/agents/graph.py`: `router_node` is the new entry point
  (was `retrieve_node`); `add_conditional_edges` dispatches to
  `fast`/`retrieve→generate`/`tool`/`fallback` based on `state["route"]`.
  New terminal nodes `fast_node` (canned replies), `tool_node` (graceful
  stub — no real tool-calling exists yet), `fallback_node` (fixed
  deflection). `router_node` fails soft (defaults to RAG) on an
  unexpected classification error.
- `src/voice_rag/agents/state.py`: `AgentState` gained `route`,
  `route_confidence`, `route_method`, `route_pattern`.
- `src/voice_rag/config.py` / `src/voice_rag/utils/latency.py`: new
  `router` latency budget stage (10ms; `Stage.ROUTER`); `retrieval`'s
  budget trimmed 120ms→110ms to make room without changing
  `total_ttfa_ms` (justified by ADR 0004's measured ~35.5ms p50 usage).
  `configs/latency_budgets.yaml`/`.env.example` updated to match.
- `tests/fixtures/router_eval/queries.py` (80 labeled utterances, 20 per
  route, 3 categories); `scripts/evaluate_router.py` (accuracy, confusion
  matrix, false-RAG rate, false-TOOL rate); `scripts/benchmark_router.py`
  (`LatencyTracker`-based `router_node()` latency + per-route full-turn
  comparison).
- `tests/unit/test_router.py` (16 new tests); `tests/unit/test_graph.py`
  (6 new router-dispatch tests + 2 updated existing tests).
- `docs/adr/0006-fast-router.md`.

### Notes

- **The first evaluation run caught a real bug**, not just a low score:
  the 256-dim hashing-embedding similarity tier could produce a
  *confidently wrong* match from hash-collision noise alone, with zero
  real shared vocabulary between query and example (gibberish scoring
  0.38 "confidence" against an unrelated TOOL canonical example). Fixed
  with a token-overlap gate (the winning example must share at least one
  real, non-generic token with the query) plus a handful of heuristic
  pattern expansions for common phrasings ("cheers," "hiya," "take it
  easy," "ok great") the closed FAST set was missing. Accuracy: 81.2% →
  87.5%.
- **Final accuracy**: 87.5% overall (FAST 100%, RAG 95.2%, TOOL 90.0%,
  FALLBACK 63.2%). **False RAG rate 0.119, false TOOL rate 0.017** — the
  metric this task called the costlier mistake (TOOL implies a
  side-effecting action once real tool-calling exists) came out
  strongest. FALLBACK's lower accuracy is an honestly-reported,
  open-ended limitation (recognizing arbitrary novel out-of-scope topics
  with a fixed pattern list isn't fully solvable) — most of those misses
  default to RAG, not a wrong answer spoken to a caller, per the
  router's deliberate "RAG is the safe default" design.
- **Latency, measured with `LatencyTracker`** (the task's explicit ask):
  `router_node()` p50 **0.009ms** against the new 10ms budget, **0/200
  breaches**. FAST/TOOL/FALLBACK full-turn latency already ~2.5x faster
  than the RAG route in this environment (no real retrieval/LLM backing)
  — the real payoff is far larger once real retrieval (~35.5ms, ADR
  0004) and a real LLM call (budgeted 150ms) are actually running on the
  RAG route only.
- **Decision: kept.**

### Added — Grounded streaming LLM generation, `generate_node` real (2026-08-24)

- `src/voice_rag/llm/providers.py`: `StreamingLLMProvider` `Protocol`
  (mirrors `rag/retriever.py`'s pattern) + `AnthropicStreamingProvider`
  (official `anthropic` SDK, `AsyncAnthropic`, `messages.stream()`,
  thinking explicitly disabled for TTFT) + `OpenAIStreamingProvider`
  (official `openai` SDK, `AsyncOpenAI`, `chat.completions.create(stream=True)`)
  — both lazy-imported, provider-agnostic via `Settings.llm_provider`.
  `build_llm_provider(settings)` / `get_llm_provider()` (`@lru_cache`)
  factory pair, mirrors `rag/retriever.py:build_retriever`/`get_retriever`.
- `src/voice_rag/llm/prompts.py`: `build_system_prompt(chunks)` — pure
  function encoding the voice + grounding guardrails (conversational/
  short-sentence phrasing, "NO EVIDENCE = NO FACTUAL CLAIM," never naming
  internal RAG mechanics).
- `src/voice_rag/llm/streaming.py`: `stream_response(query, context,
  provider=None)` real — builds the grounded prompt, delegates to the
  resolved provider, async-generator-lazy so TTFT can be isolated.
- `src/voice_rag/agents/graph.py`: `generate_node` real — calls
  `stream_response()`, measures TTFT with `LatencyTracker` (isolated to
  just the first token, not total generation), skips the LLM entirely
  (deterministic, code-level guarantee) when `retrieved_chunks` is empty,
  fails soft into a fixed response on a generation error.
- `src/voice_rag/config.py`: `Settings` gained `llm_max_tokens` (default
  400 — a voice-UX cap, not primarily a cost control).
- `pyproject.toml`: new `llm` extra (`anthropic`, `openai`).
- `scripts/benchmark_llm.py`: harness-overhead TTFT benchmark (a
  configurable-delay fake provider stands in for a real network call —
  no real key was available; see Notes).
- `tests/unit/llm/` (26 new tests: `test_prompts.py`, `test_providers.py`,
  `test_streaming.py`); `tests/unit/test_graph.py` (6 new + 1 updated
  `generate_node`/retrieval-wiring tests); `tests/unit/conftest.py`
  (`FakeStreamingProvider` shared test double).
- `tests/integration/llm/test_llm_integration.py` (6 new tests, gated on
  real `ANTHROPIC_API_KEY`/`OPENAI_API_KEY`).
- `docs/adr/0005-streaming-llm-generation.md`.

### Notes

- **Two-layer grounding**: the system prompt instructs "no evidence, no
  factual claim," but the empty-`retrieved_chunks` case is *also*
  enforced in code — `generate_node` never calls the LLM at all then, so
  that specific case doesn't depend on model compliance. The prompt
  instruction remains the only mechanism for "chunks present but don't
  actually answer the question," which only the model can judge.
- **Latency, honestly incomplete**: no `ANTHROPIC_API_KEY`/
  `OPENAI_API_KEY` was available in this environment. What *was*
  measured: `generate_node`'s own harness overhead (prompt build +
  `LatencyTracker` + dispatch), using a zero-delay fake provider — p50
  **0.007ms** against the 150ms `llm_ttft` budget, 0/200 breaches. What
  was **not** measured, and is not claimed: real provider network+model
  TTFT. See ADR 0005 "Limits" for the full accounting, including the
  unvalidated "disable thinking on Sonnet 5" decision.
- `response_is_grounded` remains `bool(response_text)` — a shallow
  heuristic, not per-claim verification. Not solved by this change; see
  ADR 0005 and `docs/development/langgraph_development.md`.
- No incremental TTS hand-off yet — `generate_node` fully buffers the
  stream into `response_text`; there's no TTS consumer to stream to
  until the voice loop (Phase 1) exists.
- **Decision: kept**, with the real-provider latency gap explicitly
  flagged rather than assumed closed.

### Added — Wire hybrid + reranked retrieval into `agents/graph.py` (2026-08-24)

- `src/voice_rag/rag/retriever.py`: `RagRetriever` (adapts
  `RagPipeline.aretrieve_reranked()` to the `Retriever` Protocol via
  `.to_state_chunk()`), `build_retriever(settings)` (eager index load/
  ingest, never inside `retrieve_node`), `get_retriever()` (`@lru_cache`,
  mirrors `get_settings()`). `NotImplementedRetriever` kept as an
  explicit placeholder, no longer the graph's default.
- `src/voice_rag/config.py`: `Settings` gained `rag_index_path` /
  `rag_docs_dir` (env `RAG_INDEX_PATH` / `RAG_DOCS_DIR`) — the
  graph-integration config surface, at most one expected to be set.
- `src/voice_rag/agents/graph.py`: `retrieve_node` is real — calls
  `get_retriever()`, measured with `LatencyTracker` against the 120ms
  retrieval budget (duration surfaced into `state["latency_ms"]`), fails
  soft into `retrieved_chunks: []` on any exception instead of crashing
  the turn. `generate_node`/`llm/` untouched — still Phase 1 stubs.
- `tests/unit/rag/test_retriever.py` (9 new tests); `tests/unit/test_graph.py`
  gained a real-retrieval test and a renamed/clarified stub-path test.
- `docs/adr/0004-wiring-retrieval-into-the-graph.md`.

### Notes

- **Correctness**: both states tested — unconfigured (no
  `RAG_INDEX_PATH`/`RAG_DOCS_DIR`, the default env) returns `[]` for a
  real reason now, not a hardcoded stub; configured (`RAG_DOCS_DIR` set)
  returns real, source-attributed, reranked chunks and
  `response_is_grounded` reflects it.
- **Latency, measured end-to-end through the compiled graph**: p50
  35.5ms, p95 39.7ms, mean 35.9ms, **0/200 breaches** against the 120ms
  retrieval budget (34-chunk corpus). Higher than ADR 0003's standalone
  *sync* benchmark (18.1ms p50) — isolated the entire gap to the
  already-documented (ADR 0002) `asyncio.gather` concurrency tax, not new
  overhead from the graph wiring itself (confirmed by calling
  `pipeline.aretrieve_reranked()` directly, no graph, at ~35.0ms — same
  number). `retrieve_node` must stay async per CLAUDE.md rule 1, so this
  is the architecturally correct tradeoff, still well inside budget.
- **Decision: kept.**

### Added — Lexical reranking, standalone (2026-08-24)

- `src/voice_rag/rag/reranker.py`: `lexical_score()` (query-term coverage
  + heading-path coverage + phrase-match bonus, pure Python, no new
  dependency), `rerank()` (pool-normalized blend with the original fused
  score), `RerankingRetriever` (wraps `HybridRetriever`, widens the
  candidate pool before truncating to `top_k`) — see
  `docs/adr/0003-lexical-reranking.md` for why lexical, not a
  cross-encoder.
  - `config.py` — `RagConfig` gained `rerank_pool_size`, `rerank_weight`,
    `rerank_heading_weight`, `rerank_phrase_bonus` (env-overridable).
  - `pipeline.py` — new `RagPipeline.retrieve_reranked()`/
    `aretrieve_reranked()`, additive alongside `retrieve()`/
    `retrieve_hybrid()`.
- `scripts/evaluate_retrieval.py` — added a fourth `reranked` method
  column and a hybrid-vs-reranked before/after comparison alongside the
  existing dense-vs-hybrid one.
- `scripts/benchmark_rag.py` — added `--method {dense,hybrid,reranked}`.
- `tests/unit/rag/test_reranker.py` (34 tests) and 3 new tests in
  `test_pipeline.py`.
- `docs/adr/0003-lexical-reranking.md`.

### Notes

- **Evaluation result**: MRR +0.021 at both top_k=5 and top_k=3 vs.
  hybrid, with **zero Hit Rate regression** at either cutoff — a clean
  win, not a mixed one. By category, the win is entirely on keyword-style
  queries (lexical coverage/heading/phrase signal); semantic-style
  queries are unchanged (the lexical reranker has no signal there by
  design, so it's a no-op, not a regression). See
  `docs/adr/0003-lexical-reranking.md` for the full breakdown.
- **Latency, measured**: ~0.5ms p50 overhead over hybrid at 34-chunk
  scale (17.6ms -> 18.1ms), 0/200 budget breaches against the 120ms
  retrieval budget across both corpus scales tested.
- **Decision: kept.**

### Added — Hybrid RAG (RRF), standalone (2026-08-20)

- `src/voice_rag/rag/`: BM25 sparse retrieval and Reciprocal Rank Fusion,
  still standalone (independent of LiveKit/FastAPI/LangGraph; not wired
  into `rag/retriever.py`/`agents/graph.py`) — see
  `docs/adr/0002-hybrid-rrf-retrieval.md`.
  - `tokenize.py` — tokenizer shared by dense hashing and BM25 (promoted
    out of `embeddings.py`).
  - `sparse_retriever.py` — `BM25Index` + `SparseRetriever`, pure Python
    (no `rank-bm25` dependency, removed from the `rag` extra).
  - `filtering.py` — `matches_filter`, shared by `LocalVectorStore.search()`
    and `BM25Index.search()`, applied before ranking/truncation.
  - `hybrid_retriever.py` — `reciprocal_rank_fusion` (rank-based, not the
    alpha-weighted blend `RAG_HYBRID_ALPHA` sketches — see the ADR),
    `deduplicate` (Jaccard near-duplicate removal), `HybridRetriever`
    (sync + `asyncio.gather`-concurrent async).
  - `vector_store.py` — added `metadata_filter` param and a `chunks()`
    accessor (used to rebuild the sparse index on `RagPipeline.load()`).
  - `pipeline.py` — `RagPipeline.retrieve()` (dense) unchanged in
    signature/behavior; new `retrieve_sparse()`/`retrieve_hybrid()` (+
    `aretrieve_*`); `ingest()` now feeds both indices from one chunk list.
  - `config.py` — `RagConfig` gained `bm25_k1`/`bm25_b`, `rrf_k`,
    `hybrid_candidate_multiplier`/`hybrid_min_candidate_k`,
    `dedup_similarity_threshold`.
- `scripts/evaluate_retrieval.py` — Hit Rate@k/MRR@k/latency evaluation,
  dense vs. sparse vs. hybrid, against a new labeled eval corpus
  (`tests/fixtures/rag_eval/`, 12 docs, 24 queries).
- `tests/unit/rag/{test_sparse_retriever,test_hybrid_retriever,test_filtering}.py`
  and extensions to `test_pipeline.py`/`test_config.py`/`test_vector_store.py`
  (44 new/changed unit tests); `tests/integration/rag/test_hybrid_integration.py`
  (8 new integration tests).
- `docs/adr/0002-hybrid-rrf-retrieval.md`.

### Notes

- **Evaluation result, reported honestly**: Hit Rate/MRR were mixed at
  top_k=5 (Hit Rate regressed slightly, MRR ticked up marginally vs.
  dense-only) and a clear win at top_k=3 on the (small, foundation-scale)
  eval corpus. Do not read this change as "hybrid retrieval is better" —
  see `docs/adr/0002-hybrid-rrf-retrieval.md` for the full numbers and
  caveats.
- **Concurrency, measured**: the required `asyncio.gather` dense+sparse
  path is currently ~2x *slower* than sequential at this CPU-bound scale
  (thread-dispatch overhead) — implemented correctly per the requirement,
  not yet a latency win. Expected to reverse with real I/O-bound
  providers; unverified.
- Reranking was explicitly not added — out of scope for this change (see
  the 2026-08-24 entry above for when it was: lexical, not a
  cross-encoder, and evaluated before being kept).

### Added — RAG Foundation, standalone (2026-08-20)

- `src/voice_rag/rag/`: a standalone, dense-only RAG pipeline, independent
  of LiveKit/FastAPI/LangGraph — see
  `docs/adr/0001-standalone-rag-foundation.md` for why it's sequenced
  ahead of `ROADMAP.md`'s Phase 1 voice loop and why hybrid is
  deliberately deferred.
  - `parsing.py` — `.txt`/`.md`/`.html` (stdlib) + `.pdf` (`pypdf`, lazy).
  - `chunking.py` — `FixedSizeChunker` + heading-aware `StructuralChunker`.
  - `embeddings.py` — `LocalHashingEmbeddingProvider` (default, offline,
    deterministic) + `OpenAIEmbeddingProvider` (real, lazy-imported).
  - `vector_store.py` — `LocalVectorStore`, brute-force cosine search with
    JSONL persistence.
  - `dense_retriever.py` — `DenseRetriever`, sync + async.
  - `config.py` — `RagConfig`.
  - `pipeline.py` / `ingestion.py` — `RagPipeline` facade;
    `ingest_documents()` now has a real implementation (was
    `NotImplementedError`).
  - `rag/retriever.py` is unchanged — still the `NotImplementedRetriever`
    stub, the reserved Phase 2 hybrid/graph-integration seam.
- `scripts/benchmark_rag.py` — baseline retrieval latency benchmark using
  `LatencyTracker`, per `CLAUDE.md` rule 3.
- `tests/unit/rag/` (57 tests) and `tests/integration/rag/` (5 tests, 1
  skipped without `OPENAI_API_KEY`).
- `tests/fixtures/rag/` — sample documents used across the RAG tests.
- `pyproject.toml`: `openai`, `pypdf` added to the `rag` extra.
- `docs/adr/0001-standalone-rag-foundation.md`;
  `docs/development/rag_development.md` and `ROADMAP.md` updated to
  reflect what's actually built.

### Added — Phase 0: Foundation (2026-08-20)

- Project structure: `src/voice_rag/{api,agents,rag,voice,llm,utils}`,
  `tests/{unit,integration}`, `docs/{development,adr}`, `configs/`.
- Governance docs: `CLAUDE.md` (architecture rules), `AGENTS.md`
  (contributor conventions), `ARCHITECTURE.md` (system design),
  `ROADMAP.md` (phase plan), `PROJECT_STATUS.md` (live status).
- Development instruction docs: `docs/development/rag_development.md`,
  `docs/development/langgraph_development.md`,
  `docs/development/voice_development.md`.
- `pyproject.toml`: core stack (Python 3.11–3.12, FastAPI, LangGraph,
  LangChain-core, Pydantic) plus `voice`, `rag`, and `dev` optional
  dependency groups for later phases.
- `.env.example` covering LiveKit, Deepgram, Cartesia, LLM provider, and
  vector DB configuration, plus latency budget variables.
- `configs/latency_budgets.yaml` and `configs/logging.yaml`.
- Minimal FastAPI app (`voice_rag.main:app`) with `/health` and `/ready`.
- LangGraph skeleton (`voice_rag.agents.graph`) with `retrieve → generate`
  stub nodes and a flat `AgentState` schema (`voice_rag.agents.state`).
- `NotImplementedError` stubs for `rag/`, `voice/`, `llm/streaming.py` —
  intentionally unimplemented pending Phase 1/2.
- `utils/latency.py`: `LatencyTracker` for per-stage budget enforcement.
- Unit test scaffold (`tests/unit`) covering config defaults, health
  endpoints, and graph compilation/execution.

### Notes

- No advanced RAG or voice functionality implemented yet — see
  `PROJECT_STATUS.md` and `ROADMAP.md` Phase 0 exit criteria.
