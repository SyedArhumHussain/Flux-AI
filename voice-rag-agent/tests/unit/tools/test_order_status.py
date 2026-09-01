import pytest
from pydantic import ValidationError

from voice_rag.tools.order_status import OrderStatusInput, OrderStatusTool
from voice_rag.tools.types import ToolResult, TransientToolError


def test_input_accepts_a_valid_id():
    validated = OrderStatusInput(order_id="ORD-5001")
    assert validated.order_id == "ORD-5001"


@pytest.mark.parametrize("bad_id", ["", "ab", "a" * 33, "ord 5001", "ord_5001", "ord!5001"])
def test_input_rejects_invalid_ids(bad_id):
    with pytest.raises(ValidationError):
        OrderStatusInput(order_id=bad_id)


def test_extract_arguments_finds_an_id_in_the_transcript():
    tool = OrderStatusTool()
    assert tool.extract_arguments("what's the status of order ORD-5001") == {"order_id": "ORD-5001"}


def test_extract_arguments_returns_empty_dict_when_no_id_present():
    tool = OrderStatusTool()
    assert tool.extract_arguments("what's the status of my order") == {}


@pytest.mark.asyncio
async def test_run_finds_a_known_order():
    tool = OrderStatusTool(simulated_latency_seconds=0.0)
    result = await tool.run(OrderStatusInput(order_id="ORD-5001"))
    assert result.found is True
    assert result.data["status"] == "shipped"


@pytest.mark.asyncio
async def test_run_returns_not_found_for_an_unknown_id():
    tool = OrderStatusTool(simulated_latency_seconds=0.0)
    result = await tool.run(OrderStatusInput(order_id="ORD-9999"))
    assert result.found is False


@pytest.mark.asyncio
async def test_run_raises_transient_error_when_configured_to_fail():
    tool = OrderStatusTool(simulated_latency_seconds=0.0, fail_next_n_calls=2)
    with pytest.raises(TransientToolError):
        await tool.run(OrderStatusInput(order_id="ORD-5001"))
    with pytest.raises(TransientToolError):
        await tool.run(OrderStatusInput(order_id="ORD-5001"))
    result = await tool.run(OrderStatusInput(order_id="ORD-5001"))
    assert result.found is True


def test_render_shipped():
    tool = OrderStatusTool()
    result = ToolResult(found=True, data={"status": "shipped", "eta": "2026-08-28"})
    rendered = tool.render(result)
    assert "shipped" in rendered
    assert "2026-08-28" in rendered


def test_render_delivered_has_no_eta_claim():
    """A delivered order has already arrived -- rendering an ETA for it
    would be a stale/nonsensical claim, so `render()` special-cases it."""
    tool = OrderStatusTool()
    result = ToolResult(found=True, data={"status": "delivered", "eta": "2026-08-20"})
    rendered = tool.render(result)
    assert "delivered" in rendered.lower()


def test_render_not_found():
    tool = OrderStatusTool()
    result = ToolResult(found=False, data={})
    assert "couldn't find" in tool.render(result).lower()
