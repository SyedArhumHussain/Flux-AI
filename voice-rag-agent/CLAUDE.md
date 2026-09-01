# CLAUDE.md

Instructions for Claude Code (and any other AI agent) working in this
repository. These rules are not suggestions — they encode hard product
requirements (latency, factual grounding) that are cheap to violate
accidentally and expensive to violate in production. If a change conflicts
with a rule below, stop and flag it rather than silently working around it.

## Project

A production-grade, real-time **Voice-RAG Agent**:

```
Caller audio → LiveKit → Deepgram Nova-3 (STT) → LangGraph (orchestration)
    → Hybrid RAG (retrieval) → streaming LLM (generation) → Cartesia (TTS) → Caller audio
```

See `ARCHITECTURE.md` for the full system design and `ROADMAP.md` for phase
sequencing. This file governs *how* to build it; those files govern *what*
is being built and *when*.

## Core architecture rules

### 1. The critical path is sacred — optimize for sub-500ms TTFA

**TTFA (Time-To-First-Audio)** — the time from the caller finishing a
sentence to the first byte of the agent's spoken reply reaching them — is
the north-star metric. Target: **p50 < 500ms end-to-end**.

The critical path is five stages, budgeted in
`configs/latency_budgets.yaml`:

| Stage | Budget | Component |
|---|---|---|
| STT finalization | 150ms | Deepgram Nova-3 streaming |
| Routing | 10ms | Fast Router (deterministic, no LLM call — see `docs/adr/0006-fast-router.md`) |
| Retrieval | 110ms | Hybrid RAG (RAG route only) |
| LLM time-to-first-token | 150ms | Streaming LLM (RAG route only) |
| TTS time-to-first-byte | 80ms | Cartesia |
| **Total** | **500ms** | |

Retrieval and LLM generation only run on the router's RAG route — FAST/
TOOL/FALLBACK routes skip both (`docs/adr/0006-fast-router.md`), so their
actual path is shorter than this table's worst case, not longer.

Rules that follow from this:

- **Every new node on the critical path must declare its latency budget**
  and be measured with `voice_rag.utils.latency.LatencyTracker`. If it has
  no budget, it does not belong on the critical path — move it off (async,
  cached, precomputed, or post-response) instead of quietly eating into
  another stage's budget.
- **Stream everything that can stream.** LLM generation streams tokens;
  TTS synthesis streams audio from the first available sentence/clause —
  never wait for the full LLM response before starting TTS. Retrieval
  should return as soon as a sufficient top-k is available, not after
  exhaustive reranking.
- **No blocking I/O on the hot path.** All provider calls (Deepgram,
  vector DB, LLM, Cartesia) are `async`. A synchronous call anywhere in
  `retrieve_node` → `generate_node` → TTS is a bug.
- **Prefer cheap correctness checks over expensive ones on the hot path.**
  Heavier validation (citation checking, reranking, guardrails) that
  cannot fit its budget runs *after* the response starts streaming, or is
  precomputed at ingestion time — not synchronously in the reply path.
- **Measure, don't guess.** Any PR that touches `agents/graph.py`,
  `rag/`, `llm/`, or `voice/` must show the latency impact (tracker output
  or a benchmark), not just an assertion that "it should be fast."

### 2. RAG / LangGraph is the focus — not generic chat

This is not a general chatbot with retrieval bolted on. The LangGraph graph
*is* the product. Concretely:

- Every conversational turn is a graph invocation (`agents/graph.py`), not
  an ad hoc function call. New capabilities are added as graph nodes/edges,
  not as branches inside a single monolithic handler.
- Retrieval (`rag/`) is **hybrid** — dense (semantic/embedding) search
  fused with sparse (BM25/keyword) search — because voice queries are
  short, colloquial, and often contain exact terms (names, IDs, product
  names) that dense-only retrieval misses. Do not silently drop to
  dense-only "for simplicity"; if you must, say so explicitly and log it
  as a known gap.
- State flows through `agents/state.py:AgentState`. Keep it flat and
  serializable — LangGraph checkpoints this state for persistence/replay,
  and nested custom objects break that.
- See `docs/development/langgraph_development.md` and
  `docs/development/rag_development.md` before adding graph nodes or
  retrieval logic.

### 3. Strict latency budgets — enforced, not aspirational

- Budgets live in `configs/latency_budgets.yaml` and are mirrored in
  `Settings.latency_budgets` (`src/voice_rag/config.py`). Change the YAML
  *and* confirm the settings model still matches — do not let them drift.
- A stage that exceeds its budget must be logged as a warning at minimum
  (`LatencyTracker` already does this). Do not swallow or downgrade these
  warnings to `debug`.
- If a feature cannot fit inside its stage's budget, the default answer is
  **no**, not "we'll optimize later." Bring it to the design (ADR) before
  merging something you already know is over budget.
- Any dependency added to the hot path (a new retrieval reranker, a new
  guardrail model, a new LLM call) must include a latency estimate in its
  PR description.

### 4. No fabricated information — grounding is non-negotiable

The agent answers from retrieved knowledge, not from parametric memory
dressed up as fact. This is a hard product requirement, not a style
preference:

- Every factual claim in a generated response must be traceable to a
  `RetrievedChunk.source` in `AgentState.retrieved_chunks`. If
  `retrieved_chunks` is empty or insufficient, the agent must say it
  doesn't know / offer to find out — it must never guess to sound helpful.
- `response_is_grounded` in `AgentState` exists as an explicit, checkable
  signal. Do not set it `True` without genuinely verifying the response is
  supported by retrieved context.
- Do not raise `RAG_TOP_K` or loosen retrieval score thresholds "to get
  more context" as a substitute for fixing retrieval quality — that
  increases hallucination surface, not accuracy.
- System prompts for the LLM must explicitly instruct grounded,
  source-cited answers and explicitly forbid speculation. Any prompt
  change that weakens this instruction needs a reason in the commit
  message.
- This applies to voice output too: the TTS layer speaks exactly what the
  LLM grounded response contains — no injected filler claims, no invented
  small talk presented as fact.

## Stack (for reference — see pyproject.toml as source of truth)

- **Transport**: LiveKit
- **STT**: Deepgram Nova-3 (streaming)
- **Orchestration**: LangGraph
- **Retrieval**: Hybrid RAG (dense + sparse)
- **Generation**: streaming LLM (provider-agnostic via `llm/`)
- **TTS**: Cartesia (streaming)
- **API**: FastAPI
- **Language/runtime**: Python >= 3.11, < 3.13

## Current phase

**Foundation phase.** Advanced RAG and voice functionality are intentionally
*not implemented yet* — see `PROJECT_STATUS.md` and `ROADMAP.md`. Modules
under `rag/`, `voice/`, and `llm/` are stubs that raise `NotImplementedError`
by design. Do not "helpfully" implement them ahead of the roadmap without
checking in first — the foundation is meant to be validated before Phase 1
starts.

## Working conventions

- Read `AGENTS.md` for repo-wide agent/contributor conventions (structure,
  testing, style) that apply beyond these four architecture rules.
- Keep `PROJECT_STATUS.md` current — update it when a phase's scope
  actually changes state, not speculatively.
- Log architecture decisions that aren't obvious from the code as ADRs in
  `docs/adr/`.
- Never install a dependency "just in case." Add it to the relevant
  `pyproject.toml` extra (`voice`, `rag`, `dev`) only when the code that
  needs it is being written.
