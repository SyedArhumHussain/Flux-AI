"""The `Tool` Protocol — the contract every registered tool satisfies.

Structural `Protocol`, the same provider-agnostic pattern
`rag/retriever.py:Retriever`, `rag/embeddings.py:EmbeddingProvider`, and
`llm/providers.py:StreamingLLMProvider` already establish (see
`AGENTS.md`: "`Protocol`s in `rag/retriever.py` etc. are the pattern for
provider-agnostic interfaces") — `registry.py`/`agents/graph.py:tool_node`
never hard-couple to a concrete tool class.
"""

from __future__ import annotations

from typing import Any, Protocol

from voice_rag.tools.types import BaseToolInput, ToolResult


class Tool(Protocol):
    """A single callable capability `tool_node` can dispatch to.

    - `name`: stable identifier, used as the registry key and the L1
      tool-output cache key (`cache/session_cache.py:set_tool_output`).
    - `input_model`: the Pydantic model `tool_node` validates extracted
      arguments against *before* `run()` is ever called — CLAUDE.md rule
      1's "cheap correctness checks before expensive ones," applied to
      tool arguments: a malformed identifier fails fast, no network call
      (real or mocked) attempted.
    - `trigger_keywords`: the vocabulary `registry.py:ToolRegistry.select_for_query()`
      matches against `user_transcript` to decide *this* tool answers
      the turn — deliberately independent of `agents/router.py`'s own
      `route_pattern` tags, which are ambiguous between tools that both
      match the router's broad `check_status` heuristic (e.g. "check my
      order" vs. "check my account" — same router pattern, different
      tool).
    - `run()`: does the actual (here, mocked) work. May raise
      `types.TransientToolError` for a retryable failure, or any other
      exception for a permanent one — see `execution.py:execute_tool()`
      for how that distinction drives retry behavior. Must never invent
      a `ToolResult` that wasn't actually backed by a lookup (CLAUDE.md
      rule 4's grounding principle, extended to actions, same as
      `agents/graph.py:tool_node`'s existing stub docstring already
      states).
    - `render()`: turns a `ToolResult` into spoken-safe text. Pure and
      deterministic — no LLM call, matching `fast_node`'s canned-reply
      pattern — since a tool's answer is a lookup result, not a
      generative task.
    - `extract_arguments()`: best-effort, regex-based slot extraction
      from the raw transcript. Deliberately simple — this is not a real
      NLU/slot-filling system; see `extraction.py` and ADR 0008 "Limits."
    """

    name: str
    input_model: type[BaseToolInput]
    trigger_keywords: frozenset[str]

    async def run(self, tool_input: BaseToolInput) -> ToolResult: ...

    def render(self, result: ToolResult) -> str: ...

    def extract_arguments(self, query: str) -> dict[str, Any]: ...
