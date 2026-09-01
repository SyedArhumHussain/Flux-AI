"""`execute_tool()`: the strict-timeout, bounded-retry wrapper every tool
call goes through — the task's explicit "enforce strict timeouts... and
retries for transient failures" ask.

This is the **first hard-timeout mechanism in this codebase** — every
other provider call (`rag/retriever.py`, `llm/providers.py`) relies on
`utils/latency.py:LatencyTracker` to *measure and log a warning* on a
budget breach, not to actually cancel the call. Tools are different:
they can be side-effecting (a real order-management/CRM system, once
mocked, becomes real), so CLAUDE.md rule 1 ("no blocking I/O on the hot
path") gets a stricter enforcement here — a hung backend must not hang
the turn, not just be logged as having done so. See
`docs/adr/0008-tool-architecture.md` for why this is scoped to tools
specifically, and the case for eventually applying the same pattern
elsewhere.

Retry policy: only `types.TransientToolError` and an `asyncio`/
`TimeoutError` are retried, bounded by `max_retries`, with exponential
backoff (`backoff_base_seconds * 2**attempt`). Any other exception is
treated as permanent — retrying it would just waste budget on a failure
mode a second attempt can't fix (a validation bug, a malformed backend
response). Never raises: always returns a `ToolExecutionOutcome`,
mirroring `cache/manager.py:CacheLookupResult`'s "always a value" shape.
"""

from __future__ import annotations

import asyncio
import time

from voice_rag.tools.base import Tool
from voice_rag.tools.types import BaseToolInput, ToolExecutionOutcome, TransientToolError
from voice_rag.utils.logging import get_logger

logger = get_logger(__name__)


async def execute_tool(
    tool: Tool,
    tool_input: BaseToolInput,
    *,
    timeout_seconds: float,
    max_retries: int,
    backoff_base_seconds: float,
) -> ToolExecutionOutcome:
    """Run `tool.run(tool_input)` under a hard per-attempt timeout, retrying
    up to `max_retries` additional times on a transient failure only.
    Structured logging (key=value, matching this codebase's existing
    convention — see `agents/router.py`/`agents/graph.py`'s log calls)
    at every attempt boundary, not just the final outcome.
    """
    start = time.monotonic()
    attempts = 0
    last_error: str | None = None
    last_kind: str | None = None

    while attempts <= max_retries:
        attempts += 1
        try:
            result = await asyncio.wait_for(tool.run(tool_input), timeout=timeout_seconds)
        except TimeoutError:
            last_error, last_kind = f"exceeded {timeout_seconds}s timeout", "timeout"
            logger.warning(
                "tool_execution: tool=%s attempt=%d outcome=timeout timeout_seconds=%.3f",
                tool.name,
                attempts,
                timeout_seconds,
            )
        except TransientToolError as exc:
            last_error, last_kind = str(exc) or type(exc).__name__, "transient"
            logger.warning(
                "tool_execution: tool=%s attempt=%d outcome=transient_error error=%s",
                tool.name,
                attempts,
                exc,
            )
        except Exception as exc:  # permanent -- do not retry
            last_error, last_kind = str(exc) or type(exc).__name__, "permanent"
            logger.exception(
                "tool_execution: tool=%s attempt=%d outcome=permanent_error", tool.name, attempts
            )
            break
        else:
            duration_ms = (time.monotonic() - start) * 1000
            logger.debug(
                "tool_execution: tool=%s attempt=%d outcome=success duration_ms=%.1f",
                tool.name,
                attempts,
                duration_ms,
            )
            return ToolExecutionOutcome(
                tool_name=tool.name,
                success=True,
                attempts=attempts,
                duration_ms=duration_ms,
                result=result,
            )

        if attempts <= max_retries:
            backoff_seconds = backoff_base_seconds * (2 ** (attempts - 1))
            await asyncio.sleep(backoff_seconds)

    duration_ms = (time.monotonic() - start) * 1000
    logger.warning(
        "tool_execution: tool=%s outcome=failed attempts=%d duration_ms=%.1f error_kind=%s",
        tool.name,
        attempts,
        duration_ms,
        last_kind,
    )
    return ToolExecutionOutcome(
        tool_name=tool.name,
        success=False,
        attempts=attempts,
        duration_ms=duration_ms,
        error=last_error,
        error_kind=last_kind,
    )
