"""`ToolRegistry` — the standalone registry the task asks for, and the
graph-integration seam `agents/graph.py:tool_node` calls into. Mirrors
`rag/retriever.py:build_retriever`/`get_retriever()` and
`cache/manager.py:build_cache_manager`/`get_cache_manager()`'s
factory-plus-`@lru_cache` pair exactly.

Standalone deliberately: nothing in this module imports `agents`/
`langgraph` — it's fully constructible and testable on its own (`registry
= ToolRegistry(); registry.register(SomeTool())`), the same
independence `rag/`'s standalone pipeline has from the graph
(`docs/adr/0001-standalone-rag-foundation.md`).
"""

from __future__ import annotations

from functools import lru_cache

from voice_rag.rag.tokenize import tokenize
from voice_rag.tools.base import Tool
from voice_rag.tools.config import ToolConfig
from voice_rag.tools.customer_lookup import CustomerLookupTool
from voice_rag.tools.order_status import OrderStatusTool
from voice_rag.utils.logging import get_logger

logger = get_logger(__name__)


class ToolRegistry:
    """Name -> `Tool` mapping, plus `select_for_query()` — a
    dependency-free keyword-overlap matcher (reuses `rag/tokenize.py`,
    the same tokenizer dense embedding/BM25/the router's similarity tier
    all already share) that decides *which* registered tool answers a
    given transcript. Deliberately not the router's job: `route_pattern`
    (`agents/router.py`) only says "this turn wants some tool," not
    which one — see `base.py:Tool`'s docstring for why.
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._order: list[str] = []

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool
        self._order.append(tool.name)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def all_tools(self) -> list[Tool]:
        return [self._tools[name] for name in self._order]

    def select_for_query(self, query: str) -> Tool | None:
        """Best-matching tool by trigger-keyword overlap with `query`'s
        tokens, or `None` if no registered tool shares any keyword with
        it — `tool_node` falls back to the existing graceful "not able
        to do that yet" response in that case, the same as it did before
        any real tools existed (ADR 0006). Ties broken by registration
        order (first-registered wins), a simple deterministic rule since
        the two shipped tools' keyword sets don't overlap by design."""
        query_tokens = set(tokenize(query))
        if not query_tokens:
            return None

        best: Tool | None = None
        best_score = 0
        for name in self._order:
            tool = self._tools[name]
            score = len(query_tokens & tool.trigger_keywords)
            if score > best_score:
                best, best_score = tool, score
        return best

    def __len__(self) -> int:
        return len(self._tools)


def build_tool_registry(config: ToolConfig | None = None) -> ToolRegistry:
    """Construct a `ToolRegistry` with the two shipped mock tools
    registered. `config` is accepted (mirroring `build_cache_manager`'s
    signature) even though the registry itself doesn't need it today —
    per-tool construction knobs (e.g. a future real-backend tool's base
    URL) would read from it here; the two mock tools use their own
    zero-config defaults."""
    del config  # unused today -- accepted for signature symmetry, see docstring
    registry = ToolRegistry()
    registry.register(CustomerLookupTool())
    registry.register(OrderStatusTool())
    logger.info("tool registry: registered %d tools: %s", len(registry), registry._order)
    return registry


@lru_cache
def get_tool_registry() -> ToolRegistry:
    """Process-wide cached registry, built once — mirrors
    `get_retriever()`/`get_cache_manager()`. Call
    `get_tool_registry.cache_clear()` (as tests do) to force a rebuild."""
    return build_tool_registry(ToolConfig.from_env())
