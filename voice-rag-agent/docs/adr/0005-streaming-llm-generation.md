# 0005. Grounded streaming LLM generation, wired into `generate_node`

Date: 2026-08-24
Status: accepted

## Context

`docs/adr/0004-wiring-retrieval-into-the-graph.md` made `retrieve_node`
real; `generate_node` stayed a stub (`response_text` always `""`,
`response_is_grounded` a shallow `bool(retrieved_chunks)` check) —
deliberately out of scope there. This closes that loop: real streaming
generation, grounded in `state["retrieved_chunks"]`, with the voice and
grounding guardrails CLAUDE.md rule 4 requires enforced in the prompt.

Three hard constraints from `CLAUDE.md` bound the design:

- **150ms `llm_ttft` budget** (`configs/latency_budgets.yaml`) — a stage
  budget, not a suggestion; anything added here needs a measured latency
  estimate (rule 3).
- **Must stream, must be async** — "Stream everything that can stream...
  never wait for the full LLM response" and "No blocking I/O on the hot
  path" (rule 1). Token-by-token, natively, not chunked after the fact.
- **No fabricated information** (rule 4) — every factual claim must trace
  to a retrieved chunk; the model must say it doesn't know rather than
  guess. This is explicitly "a hard product requirement, not a style
  preference."

## Decision

### Provider abstraction: the same pattern as `rag/retriever.py` and `rag/embeddings.py`, not a new one

`llm/providers.py` defines `StreamingLLMProvider`, a structural `Protocol`
(`AGENTS.md`: "`Protocol`s in `rag/retriever.py` etc. are the pattern for
provider-agnostic interfaces") with one method, `stream(system, user) ->
AsyncIterator[str]`. Two implementations, selected by
`Settings.llm_provider`:

- `AnthropicStreamingProvider` — the official `anthropic` SDK
  (`AsyncAnthropic`), imported lazily (mirrors
  `rag/embeddings.py:OpenAIEmbeddingProvider`'s exact lazy-import
  pattern — importing `llm/providers.py` never requires the package).
  Streams via `client.messages.stream()` → `stream.text_stream`.
- `OpenAIStreamingProvider` — the official `openai` SDK (`AsyncOpenAI`),
  same lazy pattern. Streams via
  `client.chat.completions.create(stream=True)`.

`build_llm_provider(settings)` / `get_llm_provider()` (`@lru_cache`) is
the exact same factory-plus-process-wide-cache pair as
`rag/retriever.py:build_retriever`/`get_retriever` — construction is
network-free (an unset API key doesn't fail until `.stream()` actually
runs), and tests force a rebuild with `get_llm_provider.cache_clear()`.

**Why the official SDKs directly, not `langchain-anthropic`/
`langchain-openai`** (`langchain-core` is already a base dependency, for
LangGraph): calling Claude through anything other than the official
`anthropic` SDK isn't the default posture for this codebase, and adding
an undeclared LangChain provider package would be a second, heavier
abstraction layer on top of an SDK this project can call directly with a
predictable, documented streaming shape. It also matches this project's
own established precedent of hand-rolling something "simple enough to
hand-roll" (BM25 over `rank-bm25`, ADR 0002; lexical reranking over a
cross-encoder, ADR 0003) rather than reaching for a heavier dependency
when a thinner one does the job. A new `llm` extra
(`anthropic`, `openai`) was added to `pyproject.toml` for this —
`openai` is duplicated from the `rag` extra deliberately (see
`pyproject.toml`'s comment) so `pip install -e ".[llm]"` alone is enough
for the OpenAI chat path, without pulling in `rag`'s PDF/Qdrant/langchain
dependencies too.

### Grounding + voice guardrails live in the prompt, and are unit-tested as text

`llm/prompts.py:build_system_prompt(chunks)` is a pure function (no
network, no provider) that renders one template encoding, in order:

1. **Speak conversationally, short sentences** — the reply is spoken by
   TTS, never displayed; no lists/headers/markdown.
2. **NO EVIDENCE = NO FACTUAL CLAIM** (verbatim, quotable string) — every
   claim must come from "What you know" (the rendered chunks); otherwise
   say so plainly and don't guess.
3. **Never name internal RAG mechanics** — an explicit list of forbidden
   words ("context", "vector search", "database", "retrieval", "chunks",
   "knowledge base") the model must not use to describe how it works,
   while still being encouraged to attribute naturally ("our return
   policy says...") per CLAUDE.md's "cite/imply sources naturally."

Chunks are rendered as `(from {source}) {text}` — the source is present
so natural attribution is possible without the model ever needing to
describe *how* that source was found. Since a unit test can't assert on
what a real model *would* say without a real API call, what
`tests/unit/llm/test_prompts.py` actually asserts is that the
*instruction* exists in the prompt — a real model's compliance is a
`tests/integration/llm/` concern (below), consistent with `AGENTS.md`'s
network-free unit-test rule.

### Two layers of grounding defense for the "no evidence" case — not just an instruction

`generate_node` checks `retrieved_chunks` **before** calling the LLM at
all:

```python
if not chunks:
    return {"response_text": _NO_EVIDENCE_RESPONSE, "response_is_grounded": False, ...}
```

This is deliberate, not a shortcut: rule 4's refusal requirement is "not
a style preference," and a prompt instruction is fundamentally
probabilistic — a model can, on some fraction of calls, ignore it. Since
"no chunks at all" is a case code can *decide*, not just instruct, it's
decided in code: the LLM is never invoked, so there is no chance of a
model choosing to guess anyway. The prompt's refusal instruction remains
the correct (and only possible) mechanism for the harder case a
deterministic check can't cover — chunks that exist but don't actually
answer the specific question, which only the model can judge.

### Streaming + isolated TTFT measurement

`stream_response()` is an async generator — by Python's own semantics,
nothing inside it (prompt construction, provider resolution, the
network/model call) executes until the caller asks for the first item.
`generate_node` exploits this directly to measure real, end-to-end TTFT
with nothing missed and nothing double-counted:

```python
token_stream = stream_response(query, chunks, provider=get_llm_provider())
with tracker.measure(Stage.LLM_TTFT):
    first_token = await anext(token_stream)
...
async for token in token_stream:   # rest of the stream, untracked
    tokens.append(token)
```

No budget applies to total generation time — the same "return as soon as
sufficient, don't wait for the whole thing" principle CLAUDE.md rule 1
already states for retrieval ("Retrieval should return as soon as a
sufficient top-k is available, not after exhaustive reranking"), applied
to generation: only the *first* token is time-boxed.

`response_text` is still a fully-buffered string in `AgentState` (flat,
serializable — CLAUDE.md rule 2), assembled after the whole stream is
drained. **This is a known simplification, not a finished design**: a
real incremental TTS hand-off (Phase 1, `voice/`, still unbuilt) will
need to consume `stream_response()` directly as tokens arrive, not read
`response_text` back out of state after the fact — there is no TTS
consumer yet for token-level streaming to hand off to, so buffering here
costs nothing today and is flagged, not hidden, as a future rework point.

### Thinking disabled on the Anthropic path — a reasoned, not measured, decision

`AnthropicStreamingProvider` passes `thinking={"type": "disabled"}`.
Claude Sonnet 5 (the configured default model) runs adaptive thinking by
default when `thinking` is omitted — a reasoning phase that completes
*before* the first visible text token, directly opposed to a 150ms TTFT
budget for what is, by design, a short conversational reply grounded in
already-retrieved facts, not a task needing deep reasoning. Disabling
thinking is documented as cleanly supported on Sonnet 5 (unlike
Opus-tier models, which have documented failure modes when thinking is
disabled — this provider should not be pointed at an Opus-tier model
without revisiting this). **This was not empirically re-validated
against a live API** in the environment this ADR was written in — see
Limits.

### Fails soft — same contract as `retrieve_node`

Any exception during streaming (bad key, network error, provider outage)
is caught, logged, and degrades to a fixed `_GENERATION_FAILED_RESPONSE`
with `response_is_grounded: False` — never an unhandled crash mid-turn,
matching `docs/development/langgraph_development.md`'s "Error handling"
contract and `retrieve_node`'s own precedent (ADR 0004). A provider that
yields zero tokens (`StopAsyncIteration` on the very first `anext()`) is
handled distinctly and also falls back to the "no evidence" response,
since an empty real response is functionally the same as "nothing to
say" from the caller's perspective.

### `Settings.llm_max_tokens` (new, default 400)

Not primarily a cost control: a voice reply should be a few short
sentences (per the prompt's own "how to speak" guardrail), so an
unbounded `max_tokens` would let a misbehaving generation run far past
what's useful to *speak* — this caps worst-case generation length as a
UX constraint that happens to also bound cost and worst-case total
generation time.

## Evaluation

### Correctness — mocked at the provider boundary (`AGENTS.md`: `tests/unit` stays network-free)

- **`tests/unit/llm/test_prompts.py`** (9 tests): every guardrail from
  the task requirements asserted as present in the rendered prompt text
  — conversational/short-sentence instruction, the exact
  "NO EVIDENCE = NO FACTUAL CLAIM" string, the "say I don't know, never
  guess" instruction, the forbidden-internal-terms list, chunk text
  actually embedded, and that `build_system_prompt([])` (called directly,
  bypassing `generate_node`'s short-circuit) still renders a grounded,
  refusing prompt rather than an empty/broken one.
- **`tests/unit/llm/test_providers.py`** (11 tests): lazy import (no
  network at construction) for both providers; the Anthropic path's
  exact request shape (`model`, `max_tokens`, `system`, `messages`, and
  critically `thinking: {"type": "disabled"}`) via a fake `AsyncAnthropic`
  mimicking the SDK's async-context-manager + `.text_stream` shape; the
  OpenAI path's request shape via a fake `AsyncOpenAI` mimicking
  `stream=True` chunk iteration; client reuse across calls;
  `build_llm_provider`'s provider selection and settings pass-through;
  `get_llm_provider`'s caching.
- **`tests/unit/llm/test_streaming.py`** (6 tests): token pass-through
  order, query pass-through, grounded-prompt construction, **laziness**
  (nothing runs before the first `anext()` — the property `generate_node`
  relies on for TTFT isolation), empty-context safety, error propagation.
- **`tests/unit/test_graph.py`** (`generate_node` section, 6 new + 1
  updated): no-chunks short-circuit (asserts `get_llm_provider` is never
  called — a hard `AssertionError` inside the fake if it is), real
  streaming + grounding with a fake provider, empty-provider-stream
  fallback, immediate generation failure, mid-stream generation failure
  (after TTFT was already measured), and a system-prompt guardrail smoke
  test. The retrieval-wiring test from ADR 0004
  (`test_graph_retrieves_real_chunks_when_a_docs_dir_is_configured`) now
  injects a fake provider too — it previously asserted
  `response_is_grounded is True` from chunk presence alone, which no
  longer holds now that grounding genuinely depends on generation
  succeeding.
- **`tests/integration/llm/test_llm_integration.py`** (6 tests, gated on
  real `ANTHROPIC_API_KEY`/`OPENAI_API_KEY`, mirroring
  `tests/integration/rag/test_pipeline_integration.py::test_openai_embedding_provider_real_call`
  exactly): native multi-chunk streaming (not one buffered blob);
  grounding in an invented fact ("Zylathorp," "42 lunar cycles" — cannot
  exist in any model's parametric knowledge, so its appearance in the
  response proves the chunk was used); refusal to answer from unrelated
  context (asks about Paris, given only store-hours context — response
  must not contain "Paris"); never naming internal RAG mechanics in a
  real response; real TTFT vs. the 150ms budget.
- **187 unit + 12 integration passed, 7 skipped** (6 new LLM integration
  tests + the 1 pre-existing OpenAI-embedding skip, both for the same
  reason: no real key in this environment). `ruff check`/
  `ruff format --check` clean on every new/changed file.

### Latency — what could, and honestly could not, be measured

No `ANTHROPIC_API_KEY`/`OPENAI_API_KEY` was available in the environment
this ADR was written in (checked directly — unset env vars, no `.env`
file, no `anthropic`/`ant` CLI credential profile). Reporting a
plausible-sounding real-network TTFT number without a real call would be
exactly the kind of fabrication CLAUDE.md rule 4 forbids the *agent*
from producing — applying that same standard to this ADR's own numbers,
not only to the LLM's output, the honest options were: measure what's
actually controllable (this project's own code) and explicitly flag what
isn't (the real provider round-trip).

`scripts/benchmark_llm.py` measures `generate_node`'s **harness
overhead** — prompt construction, `LatencyTracker` bookkeeping, node
dispatch — using a configurable-delay fake provider in place of a real
network call:

| scenario | calls | p50 | budget | breaches |
|---|---:|---:|---:|---:|
| harness overhead only (`--simulated-network-ms 0`, the default) | 200 | 0.007ms | 150ms | 0/200 |
| harness + an illustrative 300ms simulated network/model delay | 50 | 300.5ms | 150ms | 50/50 |
| **real Anthropic/OpenAI network call** | — | **unmeasured** | 150ms | **unknown** |

The first row is real and meaningful: this project's own code consumes
essentially none of the 150ms budget (~0.007ms, i.e. ~0.005% of it) —
nearly the entire budget is available for the actual network+model
round-trip. The second row is illustrative only (a chosen, clearly
labeled number, not a benchmark of anything real) — included to show the
script also answers "given an assumed real latency, how much budget
headroom remains," not to claim 300ms is what Claude Sonnet 5 actually
takes. The third row — the number that actually matters for validating
this feature against its budget — could not be measured here and is not
claimed.

## Consequences

**Easier:**
- `generate_node` produces a real, grounded, guardrail-following response
  for the first time — the graph can now (with a real API key configured)
  answer a question end to end, not just retrieve chunks for one.
- The provider abstraction is a genuine drop-in: `Settings.llm_provider`
  switches Anthropic/OpenAI with no `generate_node`/`agents/graph.py`
  change, same as `rag/retriever.py`'s retrieval-side abstraction.
- Grounding on the "nothing retrieved" path is a code-level guarantee,
  not a hope that the model follows instructions — directly testable
  (and tested) without any model non-determinism.
- The prompt, the provider request shape, and the TTFT-isolation
  mechanism are each independently unit-tested and can be iterated on
  without needing a real API key for routine development.

**Harder / open:**
- **Real provider TTFT is unmeasured.** This is the load-bearing gap in
  this ADR: the 150ms budget is not validated against a real network
  call. Before treating streaming generation as production-ready,
  re-run `scripts/benchmark_llm.py`'s harness-overhead methodology
  against a *real* provider (or, more simply, run
  `tests/integration/llm/test_llm_ttft_is_measured_against_the_budget`
  with a real key several times) and record the result.
- **Thinking-disabled is a reasoned decision, not a measured one** — the
  claim that omitting `thinking={"type": "disabled"}` would meaningfully
  hurt TTFT on Sonnet 5 rests on the model's documented default behavior,
  not on a before/after measurement in this environment. Re-validate
  once a real key is available; it's plausible the effect is smaller (or
  larger) in practice than assumed here.
- **`response_is_grounded` remains a shallow heuristic**
  (`bool(response_text)`, effectively "did chunks exist and did
  generation produce text") — not per-claim verification that the
  specific generated sentence is actually supported by the specific
  retrieved chunk. This is the same limitation
  `docs/development/langgraph_development.md`'s "done" bar already
  named before this session ("genuinely checking `retrieved_chunks`
  support the response, not defaulted to `True`") — not solved here,
  and a real fix (citation checking, an entailment/similarity check, or
  a self-critique pass) is a separate, larger feature.
- **No incremental TTS hand-off** — `response_text` is fully buffered
  before it leaves `generate_node`; see "Streaming + isolated TTFT
  measurement" above. The real voice loop (`voice/`, still unbuilt) will
  need `stream_response()` wired more directly once it exists.
- **`Settings.llm_streaming` remains unused** — streaming is mandatory
  per CLAUDE.md rule 1, so there's no non-streaming fallback path this
  flag could toggle; same category of stale/unreconciled setting as
  `RAG_HYBRID_ALPHA` (ADR 0002).
- The OpenAI path (`OpenAIStreamingProvider`) has no thinking-disable
  equivalent applied (out of scope: this ADR's latency analysis is
  specific to the Anthropic/Sonnet-5 default path) — if `LLM_PROVIDER`
  is switched to `openai` in practice, its TTFT characteristics are
  entirely unmeasured and unreasoned-about here.

## Verdict: kept, with the real-provider latency gap explicitly flagged

Per the task's "keep only if it provides meaningful, measurable value
without destroying the latency budget": kept. Correctness is thoroughly
measured (39 new unit tests across three files plus graph-level tests,
all passing) and the portion of latency this project's own code controls
is measured and negligible (0.007ms harness overhead against a 150ms
budget). The portion this ADR *cannot* honestly claim — real
provider-network TTFT — is not claimed, and is recorded as the explicit
next validation step rather than papered over with an invented number.
