# Voice-RAG Agent

A production-grade, real-time voice agent grounded in Hybrid RAG.

```
Caller audio → LiveKit → Deepgram Nova-3 (STT) → LangGraph → Hybrid RAG
    → streaming LLM → Cartesia (TTS) → Caller audio
```

Target: **sub-500ms Time-To-First-Audio (TTFA)**, responses grounded in
retrieved sources only — no fabricated information.

**Status**: Phase 0 (Foundation) — see [`PROJECT_STATUS.md`](PROJECT_STATUS.md).

## Start here

| Doc | Purpose |
|---|---|
| [`CLAUDE.md`](CLAUDE.md) | Architecture rules (latency budgets, grounding) — read first |
| [`AGENTS.md`](AGENTS.md) | Contributor conventions, structure, testing |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | System design |
| [`ROADMAP.md`](ROADMAP.md) | Phase plan |
| [`PROJECT_STATUS.md`](PROJECT_STATUS.md) | Current state |
| [`docs/development/`](docs/development/) | RAG / LangGraph / voice implementation guides |

## Quickstart

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # fill in provider keys before Phase 1 work

pytest                                   # run unit tests
uvicorn voice_rag.main:app --reload      # run the app
curl localhost:8000/health
```

See [`AGENTS.md`](AGENTS.md) for the full setup/testing/style reference.
