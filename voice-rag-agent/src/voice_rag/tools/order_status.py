"""`OrderStatusTool` — a mock order-status lookup. Same mock-backend/
test-hook design as `customer_lookup.py`; see that module's docstring.
"""

from __future__ import annotations

import asyncio
from typing import ClassVar

from pydantic import field_validator

from voice_rag.tools.extraction import extract_identifier
from voice_rag.tools.types import BaseToolInput, ToolResult, TransientToolError
from voice_rag.utils.logging import get_logger

logger = get_logger(__name__)


class OrderStatusInput(BaseToolInput):
    """Typed, validated input for `OrderStatusTool.run()`."""

    order_id: str

    @field_validator("order_id")
    @classmethod
    def _validate_order_id(cls, value: str) -> str:
        value = value.strip()
        if not (3 <= len(value) <= 32):
            raise ValueError("order_id must be between 3 and 32 characters")
        if not all(c.isalnum() or c == "-" for c in value):
            raise ValueError("order_id must be alphanumeric (hyphens allowed)")
        return value


# Mock backend — stands in for a real order-management-system call.
_MOCK_ORDERS: dict[str, dict[str, str]] = {
    "ORD-5001": {"status": "shipped", "eta": "2026-08-28", "carrier": "FastFreight"},
    "ORD-5002": {"status": "processing", "eta": "2026-08-30", "carrier": "n/a"},
    "ORD-5003": {"status": "delivered", "eta": "2026-08-20", "carrier": "FastFreight"},
}


class OrderStatusTool:
    """Looks up an order's shipping/fulfillment status by order ID."""

    name: ClassVar[str] = "order_status"
    input_model: ClassVar[type[BaseToolInput]] = OrderStatusInput
    # Deliberately excludes "account"/"customer"/etc. — see
    # customer_lookup.py's matching note on trigger_keywords.
    trigger_keywords: ClassVar[frozenset[str]] = frozenset(
        {
            "order",
            "status",
            "shipment",
            "shipping",
            "delivery",
            "package",
            "tracking",
            "track",
            "eta",
            "carrier",
        }
    )

    def __init__(self, *, simulated_latency_seconds: float = 0.005, fail_next_n_calls: int = 0):
        self._simulated_latency_seconds = simulated_latency_seconds
        self._fail_next_n_calls = fail_next_n_calls

    def extract_arguments(self, query: str) -> dict[str, str]:
        identifier = extract_identifier(query)
        return {"order_id": identifier} if identifier else {}

    async def run(self, tool_input: OrderStatusInput) -> ToolResult:
        if self._fail_next_n_calls > 0:
            self._fail_next_n_calls -= 1
            raise TransientToolError("mock order-management backend timed out")
        if self._simulated_latency_seconds:
            await asyncio.sleep(self._simulated_latency_seconds)

        record = _MOCK_ORDERS.get(tool_input.order_id.upper())
        if record is None:
            logger.debug("order_status: no record for order_id=%s", tool_input.order_id)
            return ToolResult(
                found=False, data={}, summary=f"no order found for {tool_input.order_id}"
            )
        logger.debug(
            "order_status: found order_id=%s status=%s", tool_input.order_id, record["status"]
        )
        return ToolResult(found=True, data=dict(record), summary=record["status"])

    def render(self, result: ToolResult) -> str:
        if not result.found:
            return (
                "I couldn't find an order with that ID. "
                "Could you double-check the number and try again?"
            )
        status, eta = result.data["status"], result.data["eta"]
        if status == "delivered":
            return "That order has already been delivered."
        return f"That order is currently {status}, with an estimated arrival of {eta}."
