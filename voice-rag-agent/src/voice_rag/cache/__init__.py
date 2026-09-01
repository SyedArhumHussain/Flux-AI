"""Multi-tier caching for the Voice-RAG agent.

Three tiers, cheapest/most-precise first — see
`docs/adr/0007-multi-tier-caching.md` for the full design:

- **L1** (`session_cache.py`): in-memory, per-session state — recent
  turns and tool outputs. Not a query->response cache; a place for
  session-scoped context.
- **L2** (`response_cache.py`): exact-match, deterministic, TTL'd cache
  of `query -> response`, keyed within a namespace/tenant.
- **L3** (`semantic_cache.py`): embedding-similarity cache for
  semantically equivalent queries that don't hash-match L2.

`manager.py:CacheManager` is the single seam `agents/graph.py` calls —
mirrors `rag/retriever.py:get_retriever()` / `llm/providers.py:get_llm_provider()`'s
factory-plus-`@lru_cache` pattern.

Deliberately in-memory only, no external store (Redis, etc.) — consistent
with `ARCHITECTURE.md`'s stated non-goal ("multi-tenant conversation
persistence beyond in-memory/session state") and with the rest of this
codebase's "local/dependency-free by default" convention
(`rag/vector_store.py:LocalVectorStore`, `rag/embeddings.py:LocalHashingEmbeddingProvider`).
"""
