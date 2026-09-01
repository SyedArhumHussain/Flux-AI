# AGENTS.md

Repo-wide conventions for any coding agent (or human) contributing here.
This complements `CLAUDE.md`, which covers the non-negotiable architecture
rules (latency, grounding). This file covers day-to-day mechanics.

## Project structure

```
voice-rag-agent/
├── src/voice_rag/          # Application package (installable: `voice_rag`)
│   ├── main.py              # FastAPI entry point
│   ├── config.py            # Settings (env-driven), latency budgets
│   ├── api/                  # HTTP routes
│   ├── agents/                # LangGraph graph + shared AgentState
│   ├── rag/                    # Hybrid RAG: retriever, ingestion
│   ├── cache/                   # Multi-tier cache: L1 session, L2 exact, L3 semantic
│   ├── tools/                    # Tool registry + mock tool execution (timeout/retry)
│   ├── voice/                     # LiveKit + Deepgram + Cartesia pipeline
│   ├── llm/                        # Streaming LLM generation
│   └── utils/                       # Logging, latency tracking
├── tests/
│   ├── unit/                # Fast, no external services required
│   └── integration/         # Requires real/containerized providers
├── docs/
│   ├── development/          # RAG / LangGraph / voice implementation guides
│   └── adr/                   # Architecture decision records
├── configs/                # YAML config templates (latency budgets, logging)
├── .env.example             # Environment variable template
├── pyproject.toml
├── CLAUDE.md                # Architecture rules (read first)
├── AGENTS.md                # This file
├── ARCHITECTURE.md          # System design
├── ROADMAP.md                # Phase plan
├── PROJECT_STATUS.md         # Current state, updated per milestone
└── CHANGELOG.md
```

Rule of thumb for where new code goes: if it's on the conversational
critical path, it's a node/edge in `agents/graph.py` calling into `rag/`,
`cache/`, `tools/`, `llm/`, or `voice/`. If it's infrastructure (config,
logging, timing), it goes in `utils/`. If it's an HTTP-facing concern (health
checks, token issuance, webhooks), it goes in `api/`.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"          # core stack + test tooling
# add extras as Phase 1 work needs them:
# pip install -e ".[voice]"      # LiveKit / Deepgram / Cartesia SDKs
# pip install -e ".[rag]"        # vector DB / BM25
cp .env.example .env             # fill in real provider keys
```

## Running

```bash
uvicorn voice_rag.main:app --reload      # or: python -m voice_rag.main
curl localhost:8000/health
```

## Testing

```bash
pytest                     # runs tests/unit (fast, no external services)
pytest tests/integration   # Phase 1+, needs real/containerized providers
```

- `tests/unit` must stay dependency-free (no network, no real API keys) so
  CI is fast and deterministic. Mock provider boundaries.
- Every new graph node, retriever, or pipeline stage gets a unit test for
  its stub/contract behavior *before* the real implementation, and a real
  test once implemented.
- Latency-sensitive code (anything under a budget in
  `configs/latency_budgets.yaml`) should get a benchmark or an assertion
  using `LatencyTracker`, not just a correctness test.

## Style

- Python >= 3.11 syntax (`X | None`, `list[...]`, no `typing.Optional`).
- Format/lint with `ruff` (`ruff check .`, `ruff format .`). Type-check
  with `mypy` where practical; `Protocol`s in `rag/retriever.py` etc. are
  the pattern for provider-agnostic interfaces.
- Async by default for anything touching a provider (STT, LLM, TTS, vector
  DB) — see `CLAUDE.md` rule 1 ("no blocking I/O on the hot path").
- Prefer explicit `NotImplementedError` stubs over silent no-ops for
  unfinished functionality — a stub should fail loudly, not pretend to
  work. `rag/`/`llm/`/`cache/`/`tools/`/`voice/` have all moved past
  their own foundation-phase stubs by now; the pattern still applies to
  whatever's still unbuilt within each (e.g. `voice/`'s `stt`/`tts`/`vad`
  parameters stay injectable and `None`-able by design — explicitly
  logged when unconfigured, not silently absent — even though all three
  are wired to real providers by default as of
  `docs/adr/0010-deepgram-stt-silero-vad.md`/
  `docs/adr/0012-cartesia-streaming-tts.md`).

## Dependencies

- Core stack (`fastapi`, `langgraph`, `langchain-core`, `pydantic*`) lives
  in `[project.dependencies]` in `pyproject.toml`.
- Provider SDKs (`livekit-agents`, `livekit-plugins-deepgram`,
  `livekit-plugins-silero`, `livekit-plugins-cartesia`, `qdrant-client`,
  etc.) live in the `voice` / `rag` optional-dependency groups and are
  installed only when the code that needs them is being built — do not
  add to core dependencies "just in case."
- Test-only tooling lives in the `dev` extra.

## Commit / PR conventions

- Keep commits scoped to one logical change.
- If a change touches the critical path (`agents/graph.py`, `rag/`,
  `cache/`, `tools/`, `llm/`, `voice/`), the PR description must note the
  latency impact (see `CLAUDE.md` rule 3).
- Update `CHANGELOG.md` for user-visible or architecturally significant
  changes. Update `PROJECT_STATUS.md` when a roadmap phase's status
  actually changes.
- Non-obvious architectural decisions get an ADR in `docs/adr/` rather
  than being buried in a commit message.

## What not to do

- Don't implement Phase 1+ functionality (real retrieval, real STT/TTS,
  real streaming generation) while the foundation is still being
  validated — see `PROJECT_STATUS.md` for current phase gate.
- Don't add a dependency to unblock a quick experiment without adding it
  to the correct `pyproject.toml` group.
- Don't loosen grounding or latency rules in `CLAUDE.md` to make a feature
  easier to ship — raise it instead.
