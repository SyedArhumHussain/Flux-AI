"""Caching configuration — mirrors `rag/config.py:RagConfig`'s shape and
`from_env()` convention deliberately, so the two read as one family of
config even though this module also stays independent of
`voice_rag.config.Settings` for the same reason `RagConfig` does: it must
remain importable/testable without the full app config stack.

`semantic_similarity_threshold`'s default is not an arbitrary guess — see
`scripts/evaluate_cache_threshold.py` and
`docs/adr/0007-multi-tier-caching.md` for the sweep against
`tests/fixtures/cache_eval/queries.py` that produced it, the same
methodology `agents/router.py:_SIMILARITY_CONFIDENCE_THRESHOLD` used.
"""

from __future__ import annotations

import os

from pydantic import BaseModel, model_validator

from voice_rag.rag.embeddings import (
    EmbeddingProvider,
    LocalHashingEmbeddingProvider,
    OpenAIEmbeddingProvider,
)

# Chosen by scripts/evaluate_cache_threshold.py against
# tests/fixtures/cache_eval/queries.py (40 labeled pairs: paraphrase /
# hard_negative / unrelated), 512-dim LocalHashingEmbeddingProvider.
#
# NOT the sweep's best-F1 threshold (0.18, precision 0.600, recall
# 0.938) — that overfires on `hard_negative` pairs (9/14 misclassified
# as hits in that run), which is unacceptable given CLAUDE.md rule 4
# ("grounding is non-negotiable"): a false-positive semantic-cache hit
# serves a *wrong* answer verbatim, a categorically worse failure than a
# false-negative (which just costs one normal retrieval+generation, the
# pre-cache baseline). 0.46 is the lowest threshold in the sweep's
# highest-precision plateau (0.46/0.48/0.50 all measured precision
# 0.700, recall 0.438, f1 0.538) — the most permissive threshold at that
# precision level, i.e. the best recall obtainable without giving up
# precision. No threshold in the sweep reached a conventional 0.9
# precision floor — a structural limit of the dependency-free hashing
# embedder (it cannot separate "same vocabulary, different question"
# from a true paraphrase), not a tuning gap. See
# docs/adr/0007-multi-tier-caching.md "Evaluation"/"Limits" for the full
# sweep table and this tradeoff.
DEFAULT_SEMANTIC_SIMILARITY_THRESHOLD = 0.46

# Same dimension as the router's own similarity tier (agents/router.py)
# — deliberately re-measured, not assumed: scripts/evaluate_cache_threshold.py
# --dimension {128,256,384,512} produced *identical* precision/recall at
# every threshold across all four (this eval set's vocabulary is too
# small for higher dimensions to reduce hash-collision noise further),
# so 256 was chosen purely for L3's linear O(n * dimension) brute-force
# scan cost (see semantic_cache.py / DEFAULT_SEMANTIC_MAX_ENTRIES below)
# — half the dimension is half the per-comparison cost for zero accuracy
# loss, measured, not guessed.
DEFAULT_SEMANTIC_EMBEDDING_DIMENSION = 256

# scripts/benchmark_cache.py, sweeping entries-per-namespace at 256-dim:
# p50/p99/max (ms) at n=32/64/96/128/160/192/256 was roughly linear,
# ~0.013ms/entry — 0.44/0.64 (n=32) ... 1.66/2.28 (n=128) ... 3.24/4.37
# (n=256, already 65-87% of the 5ms cache_lookup budget with no room for
# graph/GC/system jitter). 128 keeps p99 at ~2.1ms — well under half the
# budget — while still holding a meaningful working set per tenant. See
# docs/adr/0007-multi-tier-caching.md "Evaluation" for the full sweep.
DEFAULT_SEMANTIC_MAX_ENTRIES = 128


class CacheConfig(BaseModel):
    """Tunable knobs for all three cache tiers."""

    enabled: bool = True
    default_namespace: str = "default"

    # --- L1: session cache (session_cache.py) ---
    session_ttl_seconds: float = 1800.0  # 30 minutes of caller silence
    session_max_turns: int = 10  # bounded history per session
    session_max_sessions: int = 1000  # bounded across all sessions in a namespace

    # --- L2: exact-match response cache (response_cache.py) ---
    response_ttl_seconds: float = 600.0  # 10 minutes — short enough that a
    # KB update (re-ingest) doesn't serve a stale answer for long
    response_max_entries: int = 2000  # per namespace

    # --- L3: semantic response cache (semantic_cache.py) ---
    semantic_ttl_seconds: float = 600.0
    semantic_max_entries: int = DEFAULT_SEMANTIC_MAX_ENTRIES  # per namespace — bounds the
    # brute-force scan cost per lookup, see DEFAULT_SEMANTIC_MAX_ENTRIES above
    semantic_embedding_provider: str = "local"  # "local" | "openai" — see
    # rag/config.py:RagConfig.embedding_provider for the same tradeoff;
    # "openai" cannot meet the sub-5ms cache_lookup budget synchronously
    # (a real network round trip) — see docs/adr/0007's "Limits".
    semantic_embedding_dimension: int = DEFAULT_SEMANTIC_EMBEDDING_DIMENSION
    semantic_similarity_threshold: float = DEFAULT_SEMANTIC_SIMILARITY_THRESHOLD
    openai_api_key: str | None = None

    @model_validator(mode="after")
    def _validate(self) -> CacheConfig:
        if self.session_ttl_seconds <= 0:
            raise ValueError(
                f"session_ttl_seconds must be positive, got {self.session_ttl_seconds}"
            )
        if self.session_max_turns <= 0:
            raise ValueError(f"session_max_turns must be positive, got {self.session_max_turns}")
        if self.session_max_sessions <= 0:
            raise ValueError(
                f"session_max_sessions must be positive, got {self.session_max_sessions}"
            )
        if self.response_ttl_seconds <= 0:
            raise ValueError(
                f"response_ttl_seconds must be positive, got {self.response_ttl_seconds}"
            )
        if self.response_max_entries <= 0:
            raise ValueError(
                f"response_max_entries must be positive, got {self.response_max_entries}"
            )
        if self.semantic_ttl_seconds <= 0:
            raise ValueError(
                f"semantic_ttl_seconds must be positive, got {self.semantic_ttl_seconds}"
            )
        if self.semantic_max_entries <= 0:
            raise ValueError(
                f"semantic_max_entries must be positive, got {self.semantic_max_entries}"
            )
        if self.semantic_embedding_provider not in {"local", "openai"}:
            raise ValueError(
                "semantic_embedding_provider must be 'local' or 'openai', got "
                f"{self.semantic_embedding_provider!r}"
            )
        if not (0.0 < self.semantic_similarity_threshold <= 1.0):
            raise ValueError(
                "semantic_similarity_threshold must be in (0.0, 1.0], got "
                f"{self.semantic_similarity_threshold}"
            )
        return self

    @classmethod
    def from_env(cls) -> CacheConfig:
        """Build a config from environment variables, falling back to
        defaults for anything unset. Reads plain `os.environ`, same as
        `RagConfig.from_env()`, to avoid coupling to `voice_rag.config`."""
        kwargs: dict[str, object] = {}
        if (v := os.getenv("CACHE_ENABLED")) is not None:
            kwargs["enabled"] = v.strip().lower() not in {"0", "false", "no"}
        if (v := os.getenv("CACHE_DEFAULT_NAMESPACE")) is not None:
            kwargs["default_namespace"] = v
        if (v := os.getenv("CACHE_SESSION_TTL_SECONDS")) is not None:
            kwargs["session_ttl_seconds"] = float(v)
        if (v := os.getenv("CACHE_SESSION_MAX_TURNS")) is not None:
            kwargs["session_max_turns"] = int(v)
        if (v := os.getenv("CACHE_SESSION_MAX_SESSIONS")) is not None:
            kwargs["session_max_sessions"] = int(v)
        if (v := os.getenv("CACHE_RESPONSE_TTL_SECONDS")) is not None:
            kwargs["response_ttl_seconds"] = float(v)
        if (v := os.getenv("CACHE_RESPONSE_MAX_ENTRIES")) is not None:
            kwargs["response_max_entries"] = int(v)
        if (v := os.getenv("CACHE_SEMANTIC_TTL_SECONDS")) is not None:
            kwargs["semantic_ttl_seconds"] = float(v)
        if (v := os.getenv("CACHE_SEMANTIC_MAX_ENTRIES")) is not None:
            kwargs["semantic_max_entries"] = int(v)
        if (v := os.getenv("CACHE_SEMANTIC_EMBEDDING_PROVIDER")) is not None:
            kwargs["semantic_embedding_provider"] = v
        if (v := os.getenv("CACHE_SEMANTIC_EMBEDDING_DIMENSION")) is not None:
            kwargs["semantic_embedding_dimension"] = int(v)
        if (v := os.getenv("CACHE_SEMANTIC_THRESHOLD")) is not None:
            kwargs["semantic_similarity_threshold"] = float(v)
        if (v := os.getenv("OPENAI_API_KEY")) is not None:
            kwargs["openai_api_key"] = v
        return cls(**kwargs)

    def build_semantic_embedder(self) -> EmbeddingProvider:
        """Construct the configured embedding provider for the L3 cache —
        mirrors `RagConfig.build_embedder()` exactly."""
        if self.semantic_embedding_provider == "openai":
            return OpenAIEmbeddingProvider(
                model="text-embedding-3-small", api_key=self.openai_api_key
            )
        return LocalHashingEmbeddingProvider(dimension=self.semantic_embedding_dimension)
