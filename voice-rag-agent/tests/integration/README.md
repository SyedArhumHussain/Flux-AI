# Integration tests

## `rag/` — implemented

`tests/integration/rag/` covers the standalone RAG pipeline end to end:

- `test_pipeline_integration.py` — ingest-from-disk, a persisted-store
  reload across separate `RagPipeline` instances, and a retrieval-latency
  measurement via `LatencyTracker`.
- `test_hybrid_integration.py` — dense-only vs. sparse-only vs. hybrid
  (RRF) side by side: dense path unchanged, sparse works end to end,
  hybrid results always trace back to a real dense/sparse candidate
  (never fabricated), metadata filtering honored across all three
  methods, near-duplicate removal on a synthetic heavy-overlap corpus,
  and the concurrent (`asyncio.gather`) async path matches the sync
  result set. See `docs/adr/0002-hybrid-rrf-retrieval.md` for the
  latency/quality numbers this exercises (the eval script,
  `scripts/evaluate_retrieval.py`, is the source of the actual Hit
  Rate/MRR comparison — these tests check correctness/wiring, not the
  metrics themselves).

These run with the default local (offline, dependency-free) embedder — no
real service required. One test, `test_openai_embedding_provider_real_call`,
is skipped unless `OPENAI_API_KEY` is set, since it makes real embedding
API calls.

## `llm/` — implemented, real-provider-gated

`tests/integration/llm/test_llm_integration.py` covers `llm/streaming.py`/
`llm/providers.py` against a real Anthropic/OpenAI call — skipped unless
`ANTHROPIC_API_KEY`/`OPENAI_API_KEY` is set (no key has been available in
any session so far — see `docs/adr/0005-streaming-llm-generation.md`
"Limits").

## `cache/` — implemented

`tests/integration/cache/test_cache_integration.py`: the real
`CacheManager` (not mocked) through the compiled graph over a real
ingested corpus — L2/L3 hit/miss round trips, real TTL wall-clock
expiration, a realistic multi-turn session's metrics summary, namespace
isolation. See `docs/adr/0007-multi-tier-caching.md`.

## `tools/` — implemented

`tests/integration/tools/test_tool_integration.py`: the real
`ToolRegistry` and both mock tools through the compiled graph — L1
tool-output cache reuse and its per-session isolation, a real transient-
failure-then-recovery via the tools' own fail-injection hook, concurrent
`asyncio.gather`ed tool calls. See `docs/adr/0008-tool-architecture.md`.

## `voice/` — not yet added; covered at the unit level instead

`tests/unit/voice/` already exercises real `livekit-agents` SDK types
(`AgentSession`, `ChatContext`, `LLMStream`, ...) end to end through the
real compiled graph, with only the actual network boundary
(`JobContext`'s room connection, `AgentSession.start()`) mocked — see
`docs/adr/0009-livekit-voice-layer.md`. A dedicated
`tests/integration/voice/` tier would mostly duplicate that coverage
until real STT/TTS/VAD provider plugins are wired (ADR 0009 "Limits");
add it then, when there's a real provider boundary worth separating out
the way `llm/`'s integration tier separates a real Anthropic/OpenAI call
from its mocked unit tests.

## Still empty by design

The rest of Phase 1's integration surface — real provider boundaries
against local/mocked services — isn't implemented yet:

- Deepgram Nova-3 streaming transcript handling (interim + final) —
  requires `livekit-plugins-deepgram`, not yet added (ADR 0009 "Limits")
- Cartesia streaming TTS time-to-first-byte — requires
  `livekit-plugins-cartesia`, not yet added (ADR 0009 "Limits")
- A real LiveKit room join + audio track round-trip (needs a running
  LiveKit server/credentials, not just the SDK)
- Hybrid RAG retrieval against a local Qdrant instance (dense+sparse+RRF
  is implemented and tested against `LocalVectorStore`/`BM25Index` above;
  swapping in real Qdrant, and wiring the result into
  `rag/retriever.py`/`agents/graph.py`, is still open — see
  `docs/adr/0002-hybrid-rrf-retrieval.md`)
- End-to-end TTFA budget assertion (< 500ms) across the full pipeline

These require real or containerized provider credentials and are kept
separate from `tests/unit` so `pytest tests/unit` stays fast and
dependency-free in CI.
