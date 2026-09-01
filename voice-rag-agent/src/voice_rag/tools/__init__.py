"""The tool execution layer for the TOOL route (`agents/graph.py:tool_node`).

See `docs/adr/0008-tool-architecture.md` for the full design:

- `base.py:Tool` — the structural `Protocol` every tool satisfies.
- `registry.py:ToolRegistry` — standalone name -> `Tool` registry plus
  keyword-overlap tool selection; `build_tool_registry()`/
  `get_tool_registry()` mirror `rag/retriever.py`'s factory-plus-cache
  pair.
- `execution.py:execute_tool()` — hard per-attempt timeout
  (`asyncio.wait_for`) + bounded retry on transient failures only,
  structured logging at every attempt.
- `config.py:ToolConfig` — timeout/retry policy, `from_env()`.
- `customer_lookup.py`/`order_status.py` — the two shipped mock tools.

Deliberately in-memory/mock only for now, consistent with this
codebase's "local/dependency-free by default" convention
(`rag/vector_store.py:LocalVectorStore`, `cache/`'s local caches) — a
real backend integration would implement the same `Tool` Protocol.
"""
