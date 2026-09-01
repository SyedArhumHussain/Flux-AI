import pytest

from voice_rag.tools.customer_lookup import CustomerLookupTool
from voice_rag.tools.order_status import OrderStatusTool
from voice_rag.tools.registry import ToolRegistry, build_tool_registry


def make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(CustomerLookupTool())
    registry.register(OrderStatusTool())
    return registry


def test_register_and_get():
    registry = make_registry()
    assert registry.get("customer_lookup") is not None
    assert registry.get("order_status") is not None
    assert registry.get("unknown_tool") is None


def test_register_rejects_duplicate_names():
    registry = make_registry()
    with pytest.raises(ValueError):
        registry.register(CustomerLookupTool())


def test_all_tools_returns_in_registration_order():
    registry = make_registry()
    names = [t.name for t in registry.all_tools()]
    assert names == ["customer_lookup", "order_status"]


def test_len_reflects_registered_count():
    registry = make_registry()
    assert len(registry) == 2


def test_select_for_query_picks_order_status_for_order_queries():
    registry = make_registry()
    tool = registry.select_for_query("what's the status of my order ORD-5001")
    assert tool is not None
    assert tool.name == "order_status"


def test_select_for_query_picks_customer_lookup_for_account_queries():
    registry = make_registry()
    tool = registry.select_for_query("can you pull up my customer account information")
    assert tool is not None
    assert tool.name == "customer_lookup"


def test_select_for_query_returns_none_for_unrelated_text():
    registry = make_registry()
    assert registry.select_for_query("what's the weather like today") is None


def test_select_for_query_returns_none_for_empty_query():
    registry = make_registry()
    assert registry.select_for_query("") is None


def test_select_for_query_picks_higher_scoring_tool_on_overlap():
    """A query that mentions both domains should go to whichever tool
    shares more keywords -- not an error, a deterministic tie-break."""
    registry = make_registry()
    tool = registry.select_for_query(
        "what's the shipping status and tracking for my package delivery"
    )
    assert tool is not None
    assert tool.name == "order_status"


def test_build_tool_registry_registers_both_shipped_tools():
    registry = build_tool_registry()
    assert len(registry) == 2
    assert {t.name for t in registry.all_tools()} == {"customer_lookup", "order_status"}
