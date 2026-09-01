"""`CustomerLookupTool` — a mock customer-record lookup.

"Mock" per the task: `_MOCK_CUSTOMERS` is an in-memory dict standing in
for a real CRM/customer-database call. `simulated_latency_seconds`/
`fail_next_n_calls` are constructor knobs (not used by the production
registry — see `registry.py:build_tool_registry`) that let tests exercise
real latency and real transient-failure behavior deterministically, the
same test-hook style `tests/unit/conftest.py:FakeStreamingProvider`
already uses for the LLM provider boundary.
"""

from __future__ import annotations

import asyncio
from typing import ClassVar

from pydantic import field_validator

from voice_rag.tools.extraction import extract_identifier
from voice_rag.tools.types import BaseToolInput, ToolResult, TransientToolError
from voice_rag.utils.logging import get_logger

logger = get_logger(__name__)


class CustomerLookupInput(BaseToolInput):
    """Typed, validated input for `CustomerLookupTool.run()`."""

    customer_id: str

    @field_validator("customer_id")
    @classmethod
    def _validate_customer_id(cls, value: str) -> str:
        value = value.strip()
        if not (3 <= len(value) <= 32):
            raise ValueError("customer_id must be between 3 and 32 characters")
        if not all(c.isalnum() or c == "-" for c in value):
            raise ValueError("customer_id must be alphanumeric (hyphens allowed)")
        return value


# Mock backend — stands in for a real CRM lookup. Keys are upper-cased;
# `run()` normalizes lookups the same way.
_MOCK_CUSTOMERS: dict[str, dict[str, str]] = {
    "CUST-1001": {"name": "Jordan Rivera", "tier": "gold", "email": "jordan.rivera@example.com"},
    "CUST-1002": {"name": "Alex Chen", "tier": "standard", "email": "alex.chen@example.com"},
    "CUST-1003": {"name": "Sam Patel", "tier": "gold", "email": "sam.patel@example.com"},
}


class CustomerLookupTool:
    """Looks up a customer record by ID. See module docstring for the
    mock-backend/test-hook design."""

    name: ClassVar[str] = "customer_lookup"
    input_model: ClassVar[type[BaseToolInput]] = CustomerLookupInput
    # Deliberately excludes "order"/"shipment"/etc. so a genuine order
    # query doesn't accidentally route here instead of to OrderStatusTool
    # — see registry.py:ToolRegistry.select_for_query()'s keyword-overlap
    # scoring, which picks whichever tool scores higher.
    trigger_keywords: ClassVar[frozenset[str]] = frozenset(
        {"customer", "account", "profile", "information", "details", "balance", "tier", "email"}
    )

    def __init__(self, *, simulated_latency_seconds: float = 0.005, fail_next_n_calls: int = 0):
        self._simulated_latency_seconds = simulated_latency_seconds
        self._fail_next_n_calls = fail_next_n_calls

    def extract_arguments(self, query: str) -> dict[str, str]:
        identifier = extract_identifier(query)
        return {"customer_id": identifier} if identifier else {}

    async def run(self, tool_input: CustomerLookupInput) -> ToolResult:
        if self._fail_next_n_calls > 0:
            self._fail_next_n_calls -= 1
            raise TransientToolError("mock customer backend timed out")
        if self._simulated_latency_seconds:
            await asyncio.sleep(self._simulated_latency_seconds)

        record = _MOCK_CUSTOMERS.get(tool_input.customer_id.upper())
        if record is None:
            logger.debug("customer_lookup: no record for customer_id=%s", tool_input.customer_id)
            return ToolResult(
                found=False, data={}, summary=f"no customer found for {tool_input.customer_id}"
            )
        logger.debug("customer_lookup: found customer_id=%s", tool_input.customer_id)
        return ToolResult(
            found=True,
            data=dict(record),
            summary=f"{record['name']} ({record['tier']} tier)",
        )

    def render(self, result: ToolResult) -> str:
        if not result.found:
            return (
                "I couldn't find a customer account with that ID. "
                "Could you double-check the number and try again?"
            )
        name, tier = result.data["name"], result.data["tier"]
        return f"I found the account for {name}, a {tier}-tier customer."
