"""Tool execution configuration — mirrors `cache/config.py:CacheConfig`'s
shape and `from_env()` convention deliberately (independent of
`voice_rag.config.Settings` for the same reason: stays importable/
testable without the full app config stack; bridged to `Settings` at the
call site — see `registry.py:get_tool_registry()`).

Default timing is arithmetic, not a guess — see `docs/adr/0008-tool-architecture.md`
"Evaluation": worst case (max_retries=1, 2 attempts) is
`tool_timeout_seconds * 2 + tool_retry_backoff_seconds` = 0.08*2 + 0.02 =
0.18s, under both `tool_overall_timeout_seconds` (0.19s, the hard outer
cutoff) and the `tool_execution` `LatencyTracker` budget (200ms,
`configs/latency_budgets.yaml`) with margin for node overhead (registry
selection, pydantic validation, logging).
"""

from __future__ import annotations

import os

from pydantic import BaseModel, model_validator


class ToolConfig(BaseModel):
    """Tunable knobs for tool execution — timeout/retry policy shared by
    every registered tool (per-tool overrides aren't needed yet; add a
    per-tool config dict here if a future tool needs a different budget)."""

    # Hard per-attempt cutoff (asyncio.wait_for) -- a tool call that
    # doesn't respond within this is cancelled, not just logged.
    tool_timeout_seconds: float = 0.08
    # Additional attempts after the first, retried only on a transient
    # failure (types.TransientToolError) or a timeout -- see execution.py.
    tool_max_retries: int = 1
    # Base for exponential backoff between retries: backoff_base * 2**n.
    tool_retry_backoff_seconds: float = 0.02
    # Outer safety net across the whole retry loop (defense in depth --
    # the per-attempt timeout * (max_retries + 1) + backoff already
    # bounds worst case arithmetically; this catches a bug in that math
    # rather than relying on it alone).
    tool_overall_timeout_seconds: float = 0.19

    @model_validator(mode="after")
    def _validate(self) -> ToolConfig:
        if self.tool_timeout_seconds <= 0:
            raise ValueError(
                f"tool_timeout_seconds must be positive, got {self.tool_timeout_seconds}"
            )
        if self.tool_max_retries < 0:
            raise ValueError(f"tool_max_retries must be >= 0, got {self.tool_max_retries}")
        if self.tool_retry_backoff_seconds < 0:
            raise ValueError(
                f"tool_retry_backoff_seconds must be >= 0, got {self.tool_retry_backoff_seconds}"
            )
        if self.tool_overall_timeout_seconds <= 0:
            raise ValueError(
                "tool_overall_timeout_seconds must be positive, got "
                f"{self.tool_overall_timeout_seconds}"
            )
        if self.tool_overall_timeout_seconds < self.tool_timeout_seconds:
            raise ValueError(
                "tool_overall_timeout_seconds must be >= tool_timeout_seconds, so a single "
                "attempt is never truncated by the outer cutoff before its own timeout fires"
            )
        return self

    @classmethod
    def from_env(cls) -> ToolConfig:
        """Build a config from environment variables, falling back to
        defaults for anything unset. Reads plain `os.environ`, same as
        `CacheConfig.from_env()`/`RagConfig.from_env()`."""
        kwargs: dict[str, object] = {}
        if (v := os.getenv("TOOL_TIMEOUT_SECONDS")) is not None:
            kwargs["tool_timeout_seconds"] = float(v)
        if (v := os.getenv("TOOL_MAX_RETRIES")) is not None:
            kwargs["tool_max_retries"] = int(v)
        if (v := os.getenv("TOOL_RETRY_BACKOFF_SECONDS")) is not None:
            kwargs["tool_retry_backoff_seconds"] = float(v)
        if (v := os.getenv("TOOL_OVERALL_TIMEOUT_SECONDS")) is not None:
            kwargs["tool_overall_timeout_seconds"] = float(v)
        return cls(**kwargs)
