"""Unit tests for `tools/execution.py:execute_tool()` — the strict-timeout,
bounded-retry wrapper. Uses small `FakeTool` test doubles (not the real
mock tools) so timeout/retry behavior can be tested precisely and fast,
independent of `customer_lookup.py`/`order_status.py`'s own logic."""

from __future__ import annotations

import asyncio
import time

import pytest

from voice_rag.tools.execution import execute_tool
from voice_rag.tools.types import BaseToolInput, ToolResult, TransientToolError


class _EmptyInput(BaseToolInput):
    pass


class _AlwaysSucceedsTool:
    name = "always_succeeds"
    input_model = _EmptyInput
    trigger_keywords = frozenset()

    def __init__(self):
        self.call_count = 0

    async def run(self, tool_input: _EmptyInput) -> ToolResult:
        self.call_count += 1
        return ToolResult(found=True, data={"n": self.call_count})


class _AlwaysTimesOutTool:
    name = "always_times_out"
    input_model = _EmptyInput
    trigger_keywords = frozenset()

    def __init__(self, sleep_seconds: float):
        self.sleep_seconds = sleep_seconds
        self.call_count = 0

    async def run(self, tool_input: _EmptyInput) -> ToolResult:
        self.call_count += 1
        await asyncio.sleep(self.sleep_seconds)
        return ToolResult(found=True)  # never reached under a tight timeout


class _FailsNTimesThenSucceedsTool:
    name = "fails_then_succeeds"
    input_model = _EmptyInput
    trigger_keywords = frozenset()

    def __init__(self, failures: int):
        self.remaining_failures = failures
        self.call_count = 0

    async def run(self, tool_input: _EmptyInput) -> ToolResult:
        self.call_count += 1
        if self.remaining_failures > 0:
            self.remaining_failures -= 1
            raise TransientToolError("simulated transient failure")
        return ToolResult(found=True)


class _AlwaysRaisesPermanentErrorTool:
    name = "always_permanent_error"
    input_model = _EmptyInput
    trigger_keywords = frozenset()

    def __init__(self):
        self.call_count = 0

    async def run(self, tool_input: _EmptyInput) -> ToolResult:
        self.call_count += 1
        raise ValueError("simulated permanent failure")


@pytest.mark.asyncio
async def test_succeeds_on_first_attempt():
    tool = _AlwaysSucceedsTool()
    outcome = await execute_tool(
        tool, _EmptyInput(), timeout_seconds=1.0, max_retries=1, backoff_base_seconds=0.001
    )
    assert outcome.success is True
    assert outcome.attempts == 1
    assert outcome.result.data["n"] == 1
    assert outcome.error is None


@pytest.mark.asyncio
async def test_timeout_is_enforced_and_reported():
    """The task's explicit "strict timeouts" ask: a tool sleeping longer
    than `timeout_seconds` must be cut off, not awaited to completion."""
    tool = _AlwaysTimesOutTool(sleep_seconds=1.0)
    outcome = await execute_tool(
        tool, _EmptyInput(), timeout_seconds=0.02, max_retries=0, backoff_base_seconds=0.001
    )
    assert outcome.success is False
    assert outcome.error_kind == "timeout"
    assert outcome.attempts == 1


@pytest.mark.asyncio
async def test_timeout_does_not_wait_for_the_full_sleep():
    """Proves the timeout actually cancels the call rather than merely
    racing it -- total wall-clock time must stay close to the timeout,
    not the tool's full (much longer) simulated latency."""
    tool = _AlwaysTimesOutTool(sleep_seconds=5.0)
    start = time.monotonic()
    await execute_tool(
        tool, _EmptyInput(), timeout_seconds=0.02, max_retries=0, backoff_base_seconds=0.001
    )
    elapsed = time.monotonic() - start
    assert elapsed < 1.0  # nowhere near the tool's 5s simulated latency


@pytest.mark.asyncio
async def test_transient_failure_is_retried_and_eventually_succeeds():
    tool = _FailsNTimesThenSucceedsTool(failures=1)
    outcome = await execute_tool(
        tool, _EmptyInput(), timeout_seconds=1.0, max_retries=2, backoff_base_seconds=0.001
    )
    assert outcome.success is True
    assert outcome.attempts == 2
    assert tool.call_count == 2


@pytest.mark.asyncio
async def test_transient_failure_exhausts_retries_and_reports_failure():
    tool = _FailsNTimesThenSucceedsTool(failures=5)
    outcome = await execute_tool(
        tool, _EmptyInput(), timeout_seconds=1.0, max_retries=2, backoff_base_seconds=0.001
    )
    assert outcome.success is False
    assert outcome.error_kind == "transient"
    assert outcome.attempts == 3  # 1 initial + 2 retries
    assert tool.call_count == 3


@pytest.mark.asyncio
async def test_permanent_failure_is_not_retried():
    """The task's "retries for transient failures" ask implies the
    inverse too: a non-transient error must NOT burn the retry budget --
    each retry costs real latency on a hot path."""
    tool = _AlwaysRaisesPermanentErrorTool()
    outcome = await execute_tool(
        tool, _EmptyInput(), timeout_seconds=1.0, max_retries=3, backoff_base_seconds=0.001
    )
    assert outcome.success is False
    assert outcome.error_kind == "permanent"
    assert outcome.attempts == 1  # no retries burned
    assert tool.call_count == 1


@pytest.mark.asyncio
async def test_zero_max_retries_means_exactly_one_attempt():
    tool = _FailsNTimesThenSucceedsTool(failures=1)
    outcome = await execute_tool(
        tool, _EmptyInput(), timeout_seconds=1.0, max_retries=0, backoff_base_seconds=0.001
    )
    assert outcome.success is False
    assert outcome.attempts == 1


@pytest.mark.asyncio
async def test_execute_tool_never_raises_on_any_failure_mode():
    """`tool_node`'s whole error-handling contract depends on this: a
    failure surfaces as `outcome.success is False`, never an exception."""
    for tool in (
        _AlwaysTimesOutTool(sleep_seconds=1.0),
        _FailsNTimesThenSucceedsTool(failures=99),
        _AlwaysRaisesPermanentErrorTool(),
    ):
        outcome = await execute_tool(
            tool, _EmptyInput(), timeout_seconds=0.02, max_retries=1, backoff_base_seconds=0.001
        )
        assert outcome.success is False
        assert outcome.duration_ms >= 0
