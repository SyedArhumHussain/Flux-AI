"""Central application settings, loaded from environment / .env.

All modules read configuration through `get_settings()` rather than calling
`os.environ` directly, so there is exactly one source of truth and the
values are validated once at startup.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Conventional default paths for the graph-integration seam
# (`rag/retriever.py:build_retriever`) — a single source of truth for
# `scripts/ingest_docs.py`'s own CLI defaults, so "where does ingested
# data live by convention" is defined once, not duplicated.
#
# Deliberately NOT the default for `Settings.rag_docs_dir`/`rag_index_path`
# below (both stay `None`): an unconfigured retriever is a valid, logged
# state, not an error (see docs/adr/0004-wiring-retrieval-into-the-graph.md)
# — defaulting Settings itself to a path that doesn't exist yet on a fresh
# checkout wouldn't produce real chunks, it would just replace a clear
# "unconfigured" warning with a silently-empty ingest of a missing
# directory. Run `scripts/ingest_docs.py`, then set `RAG_INDEX_PATH`
# yourself, to actually populate retrieval.
DEFAULT_RAG_DOCS_DIR = "data/knowledge_base"
DEFAULT_RAG_INDEX_PATH = "data/index.jsonl"


class LatencyBudgets(BaseSettings):
    """Hard per-stage latency budgets (ms) for the critical voice path.

    Kept in sync conceptually with configs/latency_budgets.yaml. These are
    the enforced defaults; the YAML file is the human-editable reference
    used by ops/tuning and by future dynamic-reload support.
    """

    stt_final_transcript_ms: int = Field(default=150)
    router_ms: int = Field(default=10)
    # Carved from retrieval_ms's headroom, same move ADR 0006 made for
    # router_ms — see docs/adr/0007-multi-tier-caching.md. `cache_lookup_node`
    # (agents/graph.py) tries L2 (exact) then L3 (semantic) under this
    # budget; on a hit it short-circuits retrieve/generate entirely.
    cache_lookup_ms: int = Field(default=5)
    # Trimmed from 120ms -> 110ms (ADR 0006, router_ms) -> 105ms (ADR 0007,
    # cache_lookup_ms) without changing total_ttfa_ms: measured
    # hybrid+reranked retrieval usage is ~35.5ms p50
    # (docs/adr/0004-wiring-retrieval-into-the-graph.md), well under 105ms.
    retrieval_ms: int = Field(default=105)
    llm_ttft_ms: int = Field(default=150)
    tts_ttfb_ms: int = Field(default=80)
    # Not carved from (or additive to) total_ttfa_ms: the TOOL route is
    # mutually exclusive with cache_lookup/retrieval/llm_ttft (a turn
    # takes one path or the other, never both — agents/router.py), so
    # this doesn't need to share their budget. Sized from
    # tools/config.py:ToolConfig's own worst-case arithmetic (0.18s) plus
    # headroom for node overhead — see docs/adr/0008-tool-architecture.md.
    tool_execution_ms: int = Field(default=200)
    total_ttfa_ms: int = Field(default=500)


class Settings(BaseSettings):
    """Application settings sourced from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- App ---
    app_env: Literal["development", "staging", "production"] = "development"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000

    # --- Latency budgets ---
    latency_budget_stt_ms: int = 150
    latency_budget_router_ms: int = 10
    latency_budget_cache_lookup_ms: int = 5
    latency_budget_retrieval_ms: int = 105
    latency_budget_llm_ttft_ms: int = 150
    latency_budget_tts_ttfb_ms: int = 80
    latency_budget_tool_execution_ms: int = 200
    latency_budget_total_ttfa_ms: int = 500

    # --- LiveKit ---
    livekit_url: str | None = None
    livekit_api_key: str | None = None
    livekit_api_secret: str | None = None

    # --- Deepgram ---
    deepgram_api_key: str | None = None
    deepgram_model: str = "nova-3"
    deepgram_language: str = "en-US"

    # --- Cartesia ---
    cartesia_api_key: str | None = None
    cartesia_voice_id: str | None = None
    # Corrected 2026-08-26 (ADR 0012): "sonic-english" (Phase 0's guess, made
    # before `livekit-plugins-cartesia` was ever installed) is not a valid
    # model for the installed plugin -- its `TTSModels` literal is
    # `"sonic" | "sonic-2" | "sonic-lite" | "sonic-preview" | "sonic-turbo" |
    # "sonic-3"`, confirmed by inspecting the installed package, not
    # assumed. "sonic-3" is also `cartesia.TTS.__init__`'s own default.
    cartesia_model: str = "sonic-3"

    # --- LLM ---
    llm_provider: Literal["anthropic", "openai"] = "anthropic"
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    llm_model: str = "claude-sonnet-5"
    llm_streaming: bool = True
    # Caps a single spoken reply, not a cost control: voice UX wants a few
    # short sentences, not an essay (see llm/prompts.py's "short sentences"
    # guardrail) -- also bounds worst-case generation time on the hot path.
    llm_max_tokens: int = 400

    # --- Hybrid RAG ---
    vector_db_provider: Literal["qdrant", "pinecone", "pgvector"] = "qdrant"
    vector_db_url: str = "http://localhost:6333"
    vector_db_api_key: str | None = None
    embedding_model: str = "text-embedding-3-large"
    rag_top_k: int = 8
    rag_hybrid_alpha: float = 0.5
    # Graph-integration seam (`rag/retriever.py:build_retriever`): at most
    # one of these should be set. `rag_index_path` loads a previously
    # `RagPipeline.save()`d store (`RagPipeline.load()`); `rag_docs_dir`
    # ingests a directory of documents at process startup instead. Neither
    # set means retrieval is unconfigured — `retrieve_node` returns no
    # chunks (not an error; see `data/README.md`). To populate one: run
    # `scripts/ingest_docs.py` (defaults to `DEFAULT_RAG_DOCS_DIR`/
    # `DEFAULT_RAG_INDEX_PATH` above), then set `RAG_INDEX_PATH` below.
    rag_index_path: str | None = None
    rag_docs_dir: str | None = None

    # --- Multi-tier caching (cache/) — see docs/adr/0007-multi-tier-caching.md ---
    cache_enabled: bool = True
    cache_default_namespace: str = "default"
    # L1: session cache (recent turns + tool outputs, cache/session_cache.py)
    cache_session_ttl_seconds: float = 1800.0
    cache_session_max_turns: int = 10
    cache_session_max_sessions: int = 1000
    # L2: exact-match response cache (cache/response_cache.py)
    cache_response_ttl_seconds: float = 600.0
    cache_response_max_entries: int = 2000
    # L3: semantic response cache (cache/semantic_cache.py) — threshold
    # default is empirically chosen, not arbitrary; see
    # cache/config.py:DEFAULT_SEMANTIC_SIMILARITY_THRESHOLD's docstring.
    cache_semantic_ttl_seconds: float = 600.0
    # 128 entries at 256-dim keeps the L3 brute-force scan's p99 at
    # ~2.1ms, well under the 5ms cache_lookup budget — measured via
    # scripts/benchmark_cache.py, see cache/config.py's
    # DEFAULT_SEMANTIC_MAX_ENTRIES/DEFAULT_SEMANTIC_EMBEDDING_DIMENSION.
    cache_semantic_max_entries: int = 128
    cache_semantic_dimension: int = 256
    cache_semantic_threshold: float = 0.46

    # --- Tool execution (tools/) — see docs/adr/0008-tool-architecture.md ---
    # Worst-case arithmetic (2 attempts): 0.08*2 + 0.02 = 0.18s, under
    # both tool_overall_timeout_seconds (0.19s) and the 200ms
    # tool_execution latency budget above, with margin for node overhead.
    tool_timeout_seconds: float = 0.08
    tool_max_retries: int = 1
    tool_retry_backoff_seconds: float = 0.02
    tool_overall_timeout_seconds: float = 0.19

    @property
    def latency_budgets(self) -> LatencyBudgets:
        return LatencyBudgets(
            stt_final_transcript_ms=self.latency_budget_stt_ms,
            router_ms=self.latency_budget_router_ms,
            cache_lookup_ms=self.latency_budget_cache_lookup_ms,
            retrieval_ms=self.latency_budget_retrieval_ms,
            llm_ttft_ms=self.latency_budget_llm_ttft_ms,
            tts_ttfb_ms=self.latency_budget_tts_ttfb_ms,
            tool_execution_ms=self.latency_budget_tool_execution_ms,
            total_ttfa_ms=self.latency_budget_total_ttfa_ms,
        )


@lru_cache
def get_settings() -> Settings:
    """Return the cached, process-wide Settings instance."""
    return Settings()
