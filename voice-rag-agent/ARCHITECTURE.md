# ARCHITECTURE.md

System design for the Voice-RAG Agent. This describes the target
architecture; `PROJECT_STATUS.md` tracks how much of it is actually built.

## Overview

A caller speaks to the agent over a real-time audio connection. Speech is
transcribed incrementally, the transcript drives a LangGraph orchestration
graph that retrieves grounding context (Hybrid RAG) and streams a
generated response, which is synthesized back to speech incrementally.
Every stage is streaming and budgeted so the caller hears a reply
(**TTFA**) in under 500ms.

```
Caller ──audio──▶ LiveKit ──transcript──▶ Deepgram Nova-3 ──final transcript──▶ AgentState
  ▲   (transport)                          (streaming STT)                          │
  │                                                                                  ▼
  │                                                                     ┌──────────────────────┐
  │                                                                     │      Fast Router         │
  │                                                                     │  (agents/router.py) —     │
  │                                                                     │  deterministic, no LLM     │
  │                                                                     └────────────┬────────────┘
  │                                                                                  │
  │                                            ┌────────────── RAG ──────────────────┤
  │                                            ▼                                     │  FAST / TOOL / FALLBACK
  │                                  ┌───────────────────┐                           ▼
  │                                  │     Hybrid RAG        │              canned reply / mock tool /
  │                                  │  (dense + sparse)      │              deflection — no retrieval,
  │                                  └─────────┬─────────┘              no LLM call
  │                                            │ chunks + sources                    │
  │                                            ▼                                     │
  │                                  ┌───────────────────┐                           │
  │                                  │   streaming LLM       │                        │
  │                                  │   generation             │                     │
  │                                  └─────────┬─────────┘                           │
  │                                            │ token stream                        │
  │                                            ▼                                     ▼
  │                                  ┌────────────────────────────────────────────────┐
  │                                  │                     Cartesia                       │
  │                                  │                  (streaming TTS)                    │
  │                                  └───────────────────────┬────────────────────────┘
  │                                                          │ audio stream
  └──────────────────────────────────────────────────────────┘
```

Non-RAG routes (FAST/TOOL/FALLBACK) skip Hybrid RAG and streaming LLM
generation entirely — not just "return fast," but never execute those
stages, per `docs/adr/0006-fast-router.md`.

## Components

### Transport & orchestration — LiveKit (`src/voice_rag/voice/`)
A real `livekit-agents` `Agent`/`AgentSession` (`ROADMAP.md` Phase 9,
`docs/adr/0009-livekit-voice-layer.md`) owns room lifecycle, participant
tracks, turn detection, and barge-in — the caller interrupting the agent
mid-reply, which cancels the in-flight LangGraph turn for that reply.
Barge-in is *configured* (`voice/config.py:VoiceConfig` ->
`AgentSession(turn_handling=...)`), not hand-rolled: `AgentSession` owns
cancellation internally, and `asyncio.CancelledError` propagates cleanly
through `agents/graph.py`'s existing fail-soft nodes without any special
handling needed there (proven by a test, not just designed that way).
`voice/adapter.py:LangGraphLLM` is the *only* module bridging LiveKit and
`agents/graph.py` — the graph itself has zero LiveKit awareness. Real
audio in/out is not yet exercised against a real LiveKit server (every
test mocks that boundary) — see ADR 0009 "Limits."

### STT — Deepgram Nova-3
Streaming speech-to-text. Emits interim results (for UI/early signal) and
finalized transcripts (which `AgentSession` turns into a `LangGraphLLM.chat()`
call once a turn is finalized — no separate interim/final filtering
needed in this codebase's own code). Finalization latency is budgeted at
150ms and tracked in real time as of Phase 10
(`voice/metrics.py:VoiceMetricsTracker.on_user_input_transcribed()`).
Wired via `livekit-plugins-deepgram` (a LiveKit plugin package, distinct
from the `deepgram-sdk` vendor SDK — see
`docs/adr/0010-deepgram-stt-silero-vad.md`); no real Deepgram API
key/network round-trip has been exercised in this environment yet.

### Orchestration — LangGraph (`src/voice_rag/agents/graph.py`)
The conversational turn is a graph, not a function. Current shape —
`router` is the entry point (`docs/adr/0006-fast-router.md`); the RAG
route additionally passes through a cache check before retrieval
(`docs/adr/0007-multi-tier-caching.md`):

```
router --FAST----> fast -----------------------------------------> END
router --RAG-----> cache_lookup --HIT----------------------------> END
                          `--MISS--> retrieve -> generate -> cache_store -> END
router --TOOL----> tool (real, mock backends -- ADR 0008) --------> END
router --FALLBACK-> fallback ---------------------------------------> END
```

`AgentState` (`agents/state.py`) is the single, flat, checkpoint-friendly
state object threaded through every node. Future nodes (query rewriting,
citation verification) attach here without changing the state contract.

### Routing — Fast Router (`src/voice_rag/agents/router.py`)
Classifies every turn into FAST (simple conversation)/RAG (knowledge-base
questions)/TOOL (actions — real for two intents, `customer_lookup`/
`order_status`; `cancel`/`book_schedule`/`update_account` still a stub,
`ROADMAP.md` Phase 3/5)/FALLBACK (out of scope) *before* retrieval or
generation run, so those only execute on the RAG route. Deterministic,
two-tier (regex/keyword heuristics, then hashing-embedding similarity),
no LLM call. Budgeted at 10ms. See `docs/adr/0006-fast-router.md`.

### Retrieval — Hybrid RAG (`src/voice_rag/rag/`)
Combines dense (embedding/semantic) search with sparse (BM25/keyword)
search and fuses the results (`RAG_HYBRID_ALPHA` controls the blend).
Voice queries are short and often contain exact terms (names, IDs) that
pure dense retrieval misses — hybrid is a hard requirement, not an
optimization. Every returned chunk carries a `source` for grounding.
Only runs on the RAG route (Fast Router, above). Budgeted at 105ms
(trimmed from 120ms for the router's 10ms — ADR 0006 — then from 110ms
for the cache_lookup check's 5ms — ADR 0007 — without changing the
500ms total). See `docs/development/rag_development.md`.

### Generation — streaming LLM (`src/voice_rag/llm/`)
Provider-agnostic streaming generation (Anthropic or OpenAI, selected via
`LLM_PROVIDER`), grounded strictly in `retrieved_chunks`. Streams tokens so
TTS can begin on the first complete clause rather than waiting for the
full response. Time-to-first-token budgeted at 150ms. See
`docs/development/langgraph_development.md` for the grounding/prompting
contract.

### Caching — multi-tier (`src/voice_rag/cache/`)
Three tiers ahead of retrieval/generation on the RAG route: L1 (per-
session recent turns + tool outputs, in-memory), L2 (exact-match query
-> response, TTL'd), L3 (embedding-similarity match for paraphrased
queries, TTL'd). `cache_lookup_node` tries L2 then L3 before `retrieve`
runs — a hit short-circuits the turn entirely, skipping retrieval and
generation. Namespace/tenant-scoped isolation; hit/miss/eviction metrics
per tier. Budgeted at 5ms (carved from `retrieval`'s headroom, same move
`router`'s 10ms budget made — ADR 0006). See
`docs/adr/0007-multi-tier-caching.md`.

### Tools — mock action execution (`src/voice_rag/tools/`)
Two mock tools (`customer_lookup`, `order_status`) behind a standalone
`ToolRegistry` (keyword-overlap selection, independent of the router's
own pattern tags) and a strict-timeout, bounded-retry execution wrapper
(`asyncio.wait_for` per attempt — this codebase's only hard-cancellation
mechanism, everywhere else `LatencyTracker` only measures and logs).
Typed, Pydantic-validated inputs; every failure mode (no tool matched,
invalid input, timeout, exhausted retries) degrades to a fixed,
non-fabricated response rather than crashing the turn. Only runs on the
TOOL route (Fast Router, above), replacing retrieval+generation for that
turn rather than adding to their budget. Budgeted at 200ms. See
`docs/adr/0008-tool-architecture.md`.

### TTS — Cartesia Sonic
Streaming speech synthesis starting from the first available text chunk
from the LLM stream — `AgentSession`'s own behavior once `tts=` is set,
not code this project implements. Time-to-first-byte budgeted at 80ms
and tracked in real time as of Phase 12
(`voice/metrics.py:VoiceMetricsTracker.on_conversation_item_added()`,
reading `AgentSession`'s own `tts_node_ttfb` metric). Wired via
`livekit-plugins-cartesia` (a LiveKit plugin package, distinct from the
`cartesia` vendor SDK — see `docs/adr/0012-cartesia-streaming-tts.md`);
no real Cartesia API key/network round-trip has been exercised in this
environment yet. `voice/adapter.py:LangGraphLLMStream` still streams
`generate_node`'s already-fully-buffered `response_text` word-chunked,
not truly token-by-token — TTS now receives that real incremental
stream, but the underlying LLM generation feeding it isn't incremental
yet (ADR 0005's still-open limitation).

### API — FastAPI (`src/voice_rag/main.py`, `src/voice_rag/api/`)
Process entry point and HTTP surface: health/readiness now; LiveKit room
token issuance and provider webhooks still open. The voice worker
(`voice/worker.py`) is a separate process, per LiveKit Agents
convention — this HTTP process doesn't run the voice loop itself.

### Config & cross-cutting (`src/voice_rag/config.py`, `src/voice_rag/utils/`)
- `config.py` — single source of truth for settings, loaded from `.env`.
- `utils/latency.py` — `LatencyTracker` measures each critical-path stage
  against the budgets in `configs/latency_budgets.yaml` and warns on
  breach.
- `utils/logging.py` — structured logging setup.

## Data flow per turn

1. Caller speaks; LiveKit streams audio to Deepgram Nova-3.
2. Deepgram emits a final transcript → `AgentState.user_transcript`.
3. Graph invoked: `retrieve` node queries Hybrid RAG →
   `AgentState.retrieved_chunks` (each with `source` + `score`).
4. `generate` node streams an LLM response grounded in those chunks →
   `AgentState.response_text`, `response_is_grounded`.
5. As response text streams, Cartesia synthesizes audio incrementally and
   LiveKit streams it back to the caller.
6. Every stage's duration is recorded by `LatencyTracker`; breaches are
   logged.

Steps 1–5 are all wired to real providers (Deepgram Nova-3 STT, Silero
VAD, Cartesia Sonic TTS, ADR 0010/0012) as of this session; what remains
target-state is exercising them against real provider credentials and a
real LiveKit server — see `PROJECT_STATUS.md` for what's actually
verified vs. only wired.

## Non-goals (explicitly out of scope for now)

- Multi-tenant conversation persistence beyond in-memory/session state.
- Non-voice channels (chat widget, SMS) — voice is the only interface.
- Fine-tuning or training custom models — the stack uses hosted providers.
- General-purpose chit-chat without grounding — see `CLAUDE.md` rule 4.

## Key design decisions

- **Hybrid retrieval over dense-only**: short, colloquial voice queries
  need exact-term matching sparse search can provide; dense-only was
  rejected. See `docs/development/rag_development.md`.
- **LangGraph over a hand-rolled state machine**: checkpointing, explicit
  state, and composability of nodes matter more here than raw simplicity,
  because the graph is expected to grow (query rewriting, reranking,
  tool-calling) without becoming an unmaintainable conditional tree.
- **Provider-agnostic `llm/` and `rag/` interfaces** (`Protocol`-based):
  avoids hard-coupling the graph to one vendor's SDK, since LLM/embedding
  providers are the most likely to change.
- **`voice/` depends on `agents/`, never the reverse**: LiveKit is
  treated as one more transport the graph doesn't need to know exists,
  the same way `llm/`/`rag/` treat their providers as swappable. See
  `docs/adr/0009-livekit-voice-layer.md`.
- Further significant decisions are logged individually in `docs/adr/`.

## Related docs

- `PROJECT_STATUS.md` — what's actually implemented right now.
- `ROADMAP.md` — phase sequencing.
- `CLAUDE.md` — the rules this architecture must satisfy (latency,
  grounding).
- `docs/development/` — implementation guides per subsystem.
