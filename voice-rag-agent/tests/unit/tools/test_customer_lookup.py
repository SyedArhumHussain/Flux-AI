import pytest
from pydantic import ValidationError

from voice_rag.tools.customer_lookup import CustomerLookupInput, CustomerLookupTool
from voice_rag.tools.types import ToolResult, TransientToolError


def test_input_accepts_a_valid_id():
    validated = CustomerLookupInput(customer_id="CUST-1001")
    assert validated.customer_id == "CUST-1001"


@pytest.mark.parametrize(
    "bad_id",
    ["", "ab", "a" * 33, "cust 1001", "cust_1001", "cust!1001"],
)
def test_input_rejects_invalid_ids(bad_id):
    with pytest.raises(ValidationError):
        CustomerLookupInput(customer_id=bad_id)


def test_input_rejects_unexpected_extra_fields():
    """`BaseToolInput.model_config = {"extra": "forbid"}` -- a malformed
    extraction result (e.g. a typo'd key) must fail loudly, not silently
    drop the extra field."""
    with pytest.raises(ValidationError):
        CustomerLookupInput(customer_id="CUST-1001", unexpected_field="x")


def test_extract_arguments_finds_an_id_in_the_transcript():
    tool = CustomerLookupTool()
    assert tool.extract_arguments("look up customer CUST-1001 for me") == {
        "customer_id": "CUST-1001"
    }


def test_extract_arguments_returns_empty_dict_when_no_id_present():
    tool = CustomerLookupTool()
    assert tool.extract_arguments("can you look up my account please") == {}


@pytest.mark.asyncio
async def test_run_finds_a_known_customer():
    tool = CustomerLookupTool(simulated_latency_seconds=0.0)
    result = await tool.run(CustomerLookupInput(customer_id="CUST-1001"))
    assert result.found is True
    assert result.data["name"] == "Jordan Rivera"
    assert result.data["tier"] == "gold"


@pytest.mark.asyncio
async def test_run_is_case_insensitive():
    tool = CustomerLookupTool(simulated_latency_seconds=0.0)
    result = await tool.run(CustomerLookupInput(customer_id="cust-1001"))
    assert result.found is True


@pytest.mark.asyncio
async def test_run_returns_not_found_for_an_unknown_id():
    tool = CustomerLookupTool(simulated_latency_seconds=0.0)
    result = await tool.run(CustomerLookupInput(customer_id="CUST-9999"))
    assert result.found is False
    assert result.data == {}


@pytest.mark.asyncio
async def test_run_raises_transient_error_when_configured_to_fail():
    tool = CustomerLookupTool(simulated_latency_seconds=0.0, fail_next_n_calls=1)
    with pytest.raises(TransientToolError):
        await tool.run(CustomerLookupInput(customer_id="CUST-1001"))
    # The failure counter is consumed -- the next call succeeds normally.
    result = await tool.run(CustomerLookupInput(customer_id="CUST-1001"))
    assert result.found is True


def test_render_found():
    tool = CustomerLookupTool()
    result = ToolResult(found=True, data={"name": "Jordan Rivera", "tier": "gold"})
    assert "Jordan Rivera" in tool.render(result)
    assert "gold" in tool.render(result)


def test_render_not_found():
    tool = CustomerLookupTool()
    result = ToolResult(found=False, data={})
    rendered = tool.render(result)
    assert "couldn't find" in rendered.lower()
