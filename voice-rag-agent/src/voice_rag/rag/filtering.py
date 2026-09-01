"""Metadata filtering, shared by dense (`vector_store.py`) and sparse
(`sparse_retriever.py`) search so both retrieval paths — and the hybrid
fusion above them — filter candidates identically.

Filtering happens *before* scoring/ranking, not after top-k truncation:
applying a filter to an already-truncated top-k list can wrongly drop
relevant results that would have ranked highly within the filtered
subset. Both `LocalVectorStore.search()` and `BM25Index.search()` take
`metadata_filter` and apply it while scanning the full candidate set.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from voice_rag.rag.types import Chunk

MetadataFilter = dict[str, Any] | Callable[[Chunk], bool]


def matches_filter(chunk: Chunk, metadata_filter: MetadataFilter | None) -> bool:
    """True if `chunk` satisfies `metadata_filter` (or if there is none).

    A dict filter matches when every `key: expected` pair is satisfied
    against `{"source": ..., "heading_path": ..., **chunk.metadata}`:
    list-valued fields (e.g. `heading_path`) match via membership,
    everything else via equality. A missing key never matches. A callable
    filter is just called with the chunk.
    """
    if metadata_filter is None:
        return True
    if callable(metadata_filter):
        return metadata_filter(chunk)

    combined: dict[str, Any] = {
        "source": chunk.source,
        "heading_path": chunk.heading_path,
        **chunk.metadata,
    }
    for key, expected in metadata_filter.items():
        if key not in combined:
            return False
        actual = combined[key]
        if isinstance(actual, list):
            if expected not in actual:
                return False
        elif actual != expected:
            return False
    return True
