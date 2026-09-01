import pytest

from voice_rag.tools.extraction import extract_identifier


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("what's the status of order ORD-5001", "ORD-5001"),
        ("can you look up customer CUST1002 for me", "CUST1002"),
        ("check my order 5001", "5001"),
        ("my customer id is cust-1001", "cust-1001"),
        ("check on order number 5001 please", "5001"),
    ],
)
def test_extract_identifier_finds_id_shaped_tokens(text, expected):
    assert extract_identifier(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "what's the status of my order",
        "can you look up my account",
        "",
        "hello there",
    ],
)
def test_extract_identifier_returns_none_when_nothing_id_shaped_present(text):
    assert extract_identifier(text) is None


def test_extract_identifier_ignores_short_numbers():
    """Two-digit numbers are common in ordinary speech ("in 30 minutes")
    -- the 3-digit minimum keeps those from being mistaken for an ID."""
    assert extract_identifier("call me back in 30 minutes") is None
