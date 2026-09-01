"""Shared data types for `voice_rag.tools`.

Deliberately framework-agnostic (no `langgraph`/`agents` import) — same
spirit as `rag/types.py`/`cache/types.py`. `ToolResult` is what every
concrete tool's `run()` returns; `tool_node` (`agents/graph.py`) turns it
into spoken text via `Tool.render()`, never by reading `ToolResult.data`
itself — see `base.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field


class ToolResult(BaseModel):
    """The outcome of one successful tool call — "successful" meaning the
    backend responded, not that a record was necessarily found.
    `found=False` is a real, grounded answer ("no such order exists"),
    not a failure; see `execution.py`/`agents/graph.py:tool_node` for the
    distinction between this and a `ToolExecutionOutcome` where
    `success=False` (the backend itself couldn't be reached)."""

    found: bool
    data: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""  # short, human-readable outcome description; diagnostic, not spoken directly


class TransientToolError(Exception):
    """A tool raises this to signal a retryable failure — e.g. a
    simulated flaky backend, a timeout-shaped hiccup that a second
    attempt might clear. `execution.py:execute_tool()` retries on this
    (bounded by `ToolConfig.tool_max_retries`); any other exception is
    treated as permanent and is not retried (see `execution.py`)."""


@dataclass(frozen=True)
class ToolExecutionOutcome:
    """What `execution.py:execute_tool()` returns — always, never raises
    (mirrors `cache/manager.py:CacheLookupResult`'s "always a value, not
    an exception" contract). `error_kind` is `"timeout" | "transient" |
    "permanent" | None` — diagnostic, drives `tool_node`'s logging, not
    its control flow (which only checks `success`)."""

    tool_name: str
    success: bool
    attempts: int
    duration_ms: float
    result: ToolResult | None = None
    error: str | None = None
    error_kind: str | None = None


class BaseToolInput(BaseModel):
    """Marker base class every tool's typed input model extends — lets
    `base.py:Tool`'s Protocol declare `input_model: type[BaseToolInput]`
    instead of a bare `type[BaseModel]`, and gives every tool input the
    same `model_config` (forbid unexpected extra fields, so a malformed
    extraction result fails validation loudly instead of silently
    dropping a typo'd key)."""

    model_config = {"extra": "forbid"}
