# docs/

- [`development/`](development/) — implementation guides you should read
  before writing code in the corresponding subsystem:
  - [`rag_development.md`](development/rag_development.md) — Hybrid RAG
    (`src/voice_rag/rag/`)
  - [`langgraph_development.md`](development/langgraph_development.md) —
    graph orchestration and streaming generation
    (`src/voice_rag/agents/`, `src/voice_rag/llm/`)
  - [`voice_development.md`](development/voice_development.md) — LiveKit /
    Deepgram / Cartesia pipeline (`src/voice_rag/voice/`)
- [`adr/`](adr/) — architecture decision records for significant,
  non-obvious decisions.

Top-level docs (`ARCHITECTURE.md`, `ROADMAP.md`, `PROJECT_STATUS.md`,
`CLAUDE.md`, `AGENTS.md`, `CHANGELOG.md`) live in the repo root, not here —
see the root [`README.md`](../README.md) for the full index.
