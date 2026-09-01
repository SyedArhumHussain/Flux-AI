"""Shared, deliberately simple identifier extraction from a raw voice
transcript.

This is **not** a real slot-filling/NLU system — it's a regex heuristic
that finds the first token shaped like an ID (letters+digits, optionally
hyphenated: "CUST-1001", "ORD5001", "1001") in the transcript. Real
production slot extraction (asking a clarifying follow-up question,
handling spelled-out numbers ("one oh oh one"), disambiguating multiple
candidate IDs in one utterance) is out of scope — see `docs/adr/0008-tool-architecture.md`
"Limits." Every concrete tool (`customer_lookup.py`/`order_status.py`)
uses this as its `extract_arguments()` implementation; a tool needing
different extraction logic is free not to.
"""

from __future__ import annotations

import re

# Matches an alphanumeric "ID-shaped" token: at least one digit, optional
# letters/hyphens around it, at least 3 characters total so short common
# words ("a", "to", "ok") never get mistaken for an identifier.
_ID_PATTERN = re.compile(r"\b[A-Za-z]{0,6}-?\d{3,8}\b")


def extract_identifier(text: str) -> str | None:
    """Return the first ID-shaped token in `text`, or `None` if none is
    found. Case is preserved (tools normalize as needed — e.g.
    `customer_lookup.py` upper-cases before its mock-DB lookup)."""
    match = _ID_PATTERN.search(text)
    return match.group(0) if match else None
