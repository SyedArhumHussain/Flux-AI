# Latency baseline summary (Phase 13)

Consolidates the per-stage latency numbers recorded across every prior
phase's own benchmark (each measured with
`src/voice_rag/utils/latency.py:LatencyTracker`, against the budgets in
`configs/latency_budgets.yaml`) into one table, plus the new
consolidated `total_response_ms` this phase adds
(`docs/adr/0013-voice-rag-integration-verification.md`). Every number
below is traceable to a specific `scripts/benchmark_*.py` run recorded in
the ADR named in its "Source" column — nothing here is estimated.

**Read this table's "Measured?" column before its numbers.** Three
stages (STT, LLM TTFT, TTS) have never been measured against a real
provider in any session — the same honestly-reported gap every relevant
ADR (0005/0010/0012) already carries. Reporting a real-looking number for
those would violate `CLAUDE.md` rule 3 ("measure, don't guess"); they're
marked **unmeasured** instead.

## Per-stage numbers

| Stage | Budget | p50 | p95 | p99 | Breaches | Measured? | Source |
|---|---:|---:|---:|---:|---:|:---:|---|
| STT finalization (`stt_final_ms`) | 150ms | — | — | — | — | ❌ no real Deepgram call ever made | ADR 0010 "Limits" |
| Router (`router_ms`) | 10ms | 0.0089ms | 0.4415ms | 0.6433ms | 0/200 | ✅ real (`router_node()`) | ADR 0006, `benchmark_router.py` |
| Cache lookup (`cache_lookup_ms`) | 5ms | 0.1033ms | 0.1404ms | 0.1575ms | 0/300 | ✅ real (`cache_lookup_node()`) | ADR 0007, `benchmark_cache.py` |
| Retrieval (`retrieval_ms`) | 105ms¹ | 35.5ms | 39.7ms | 46.0ms | 0/200 | ✅ real (`retrieve_node()`, through the graph) | ADR 0004, `benchmark_rag.py` |
| LLM time-to-first-token (`llm_ttft_ms`) | 150ms | — | — | — | — | ❌ no real Anthropic/OpenAI call ever made (only harness overhead, 0.007ms, is measurable without a key) | ADR 0005 "Limits" |
| Tool execution (`tool_execution_ms`, TOOL route only) | 200ms | 5.15ms | 5.18ms | 5.19ms | 0/200 | ✅ real (`tool_node()`, mock backend) | ADR 0008, `benchmark_tools.py` |
| TTS first-audio (`tts_first_audio_ms`) | 80ms | — | — | — | — | ❌ no real Cartesia call ever made | ADR 0012 "Limits" |

¹ Trimmed from the original 120ms → 110ms (ADR 0006, for `router`) → 105ms
(ADR 0007, for `cache_lookup`); `total_ttfa_target` (500ms) unchanged
throughout.

## Consolidated `total_response_ms` (new this phase)

No number existed here before Phase 13 — `LatencyTracker`'s in-graph
stages and the voice-layer's STT/TTS numbers were two disconnected
instruments (see ADR 0013 "Context"). The row below is the first time
they've been combined into one figure, via
`scripts/benchmark_voice_integration.py --runs 60` (180 simulated turns,
60 per route: FAST/RAG/TOOL):

| | p50 | p95 | p99 | max | Breaches (of 500ms budget) | Measured? |
|---|---:|---:|---:|---:|---:|:---:|
| `total_response_ms` | 99.1ms | 125.5ms | 133.3ms | 138.9ms | 0/180 | ⚠️ **partially simulated** — see below |

**What "partially simulated" means here, precisely** (see ADR 0013
"Decision" for the full mechanism): `router_ms`/`cache_lookup_ms`/
`retrieval_ms`/`tool_execution_ms` in this run are **real** — the script
drives `voice/adapter.py:run_turn()` into the actual compiled LangGraph
graph against the real fixture RAG corpus (`tests/fixtures/rag/`).
`llm_ttft_ms` is near-zero because the LLM provider is an in-process fake
token stream (no real API key available, same gap as the table above).
`stt_final_ms`/`tts_first_audio_ms` are synthetic timings standing in for
Deepgram/Cartesia (no real credentials available in this environment).
**This number demonstrates the telemetry pipeline is wired and
correlates correctly** (real per-stage numbers flow into one consolidated
total, logged and checked against budget) — it is not a claim about real
production TTFA, which remains unmeasured until real STT/LLM/TTS
credentials are exercised end to end (see "Open gaps" below).

## What this table is not

- **Not a production SLA claim.** Every ✅ row above is measured against
  this project's own local fixture-scale corpus/mock backends (small RAG
  corpus, in-memory mock tools) — real production traffic, corpus scale,
  and network variance are unmeasured (each relevant ADR already flags
  this: ADR 0002's `LocalVectorStore` scaling caveat, ADR 0008's
  simulated-vs-real-backend caveat).
- **Not evidence the 500ms TTFA target is met for a real call.** Three of
  the five stages that make up that budget (STT, LLM TTFT, TTS) have
  never been measured against a real provider. The ✅ stages alone
  (router + retrieval, worst case) sum to well under budget, but a real
  number requires real credentials, not an extrapolation from partial
  data.

## Open gaps (unchanged by this phase, tracked in their own ADRs)

1. Real Deepgram STT round-trip — never exercised (ADR 0010 "Limits").
2. Real Anthropic/OpenAI LLM TTFT — never exercised (ADR 0005 "Limits").
3. Real Cartesia TTS round-trip, including a real barge-in mid-playback
   — never exercised (ADR 0012 "Limits").
4. Real LiveKit server connection — never exercised (ADR 0009 "Limits").
5. Retrieval re-measured at production corpus scale (current corpus is a
   small fixture set) — open since ADR 0002/0004.

Once real provider credentials exist in this environment, re-run
`scripts/benchmark_voice_integration.py` with the fake LLM provider
removed and real `stt=`/`tts=` wired (i.e., through an actual LiveKit
call, not this script's direct `run_turn()` bypass) to replace every ❌/⚠️
row above with a real measurement — that is the single next step that
would close this table out completely.
