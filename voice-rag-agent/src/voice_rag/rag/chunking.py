"""Chunking strategies and metadata extraction.

Two strategies, matching `docs/development/rag_development.md`'s guidance
to prefer structural chunking where source documents have structure, and
fall back to fixed-size windows otherwise:

- `FixedSizeChunker`: sliding window over whitespace-delimited "tokens"
  with overlap.
- `StructuralChunker`: splits on Markdown headings first (tracking a
  heading path per section for citation), then applies the fixed-size
  window within any section too large to be a single chunk.

"Token" here means a whitespace-delimited word, not a model tokenizer's
token — a dependency-free approximation good enough for chunk sizing. Swap
in a real tokenizer (e.g. `tiktoken`) later if precise alignment with an
embedding model's context window matters.
"""

from __future__ import annotations

import re
from enum import StrEnum

from voice_rag.rag.types import Chunk, Document
from voice_rag.utils.logging import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"\S+")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


class ChunkingStrategy(StrEnum):
    FIXED = "fixed"
    STRUCTURAL = "structural"


def _token_spans(text: str) -> list[tuple[int, int]]:
    """Character (start, end) span of every whitespace-delimited token."""
    return [m.span() for m in _TOKEN_RE.finditer(text)]


class FixedSizeChunker:
    """Sliding window over tokens, with overlap, preserving original text."""

    def __init__(self, chunk_size: int, chunk_overlap: int):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(
        self,
        document: Document,
        heading_path: list[str] | None = None,
        text: str | None = None,
        base_offset: int = 0,
        start_index: int = 0,
    ) -> list[Chunk]:
        """Chunk `text` (default: the whole document), offsetting character
        spans by `base_offset` so they stay correct relative to the full
        document when called on a sub-section (see `StructuralChunker`)."""
        source_text = document.text if text is None else text
        spans = _token_spans(source_text)
        if not spans:
            return []

        step = self.chunk_size - self.chunk_overlap
        chunks: list[Chunk] = []
        chunk_index = start_index
        i = 0
        while i < len(spans):
            window = spans[i : i + self.chunk_size]
            char_start = window[0][0]
            char_end = window[-1][1]
            chunk_text = source_text[char_start:char_end]
            chunks.append(
                Chunk(
                    id=f"{document.id}::{chunk_index}",
                    document_id=document.id,
                    source=document.source,
                    text=chunk_text,
                    chunk_index=chunk_index,
                    token_count=len(window),
                    char_start=base_offset + char_start,
                    char_end=base_offset + char_end,
                    heading_path=heading_path or [],
                )
            )
            chunk_index += 1
            if i + self.chunk_size >= len(spans):
                break
            i += step
        return chunks


class StructuralChunker:
    """Heading-aware chunking for Markdown-structured documents.

    Splits on `#`..`######` headings, tracking a heading stack so each
    chunk carries the full path (e.g. `["Latency Budgets", "Critical Path
    Stages"]`). Falls back transparently to `FixedSizeChunker` for
    documents with no headings, or for sections that exceed `chunk_size`.
    """

    def __init__(self, chunk_size: int, chunk_overlap: int):
        self._fixed = FixedSizeChunker(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size

    def chunk(self, document: Document) -> list[Chunk]:
        lines = document.text.splitlines(keepends=True)
        sections: list[tuple[list[str], int, int]] = []  # (heading_path, char_start, char_end)
        heading_stack: list[tuple[int, str]] = []  # (level, text)

        def _append_if_nonblank(heading_path: list[str], start: int, end: int) -> None:
            # Heading lines themselves are excluded from section bodies (the
            # heading text already lives in `heading_path`); a section with
            # nothing but the heading and blank lines is skipped rather than
            # emitted as a near-empty, low-signal chunk.
            if document.text[start:end].strip():
                sections.append((heading_path, start, end))

        offset = 0
        section_start = 0
        section_heading_path: list[str] = []
        for line in lines:
            match = _HEADING_RE.match(line.rstrip("\n"))
            if match:
                _append_if_nonblank(section_heading_path, section_start, offset)
                level, heading_text = len(match.group(1)), match.group(2).strip()
                heading_stack = [h for h in heading_stack if h[0] < level]
                heading_stack.append((level, heading_text))
                section_heading_path = [h[1] for h in heading_stack]
                section_start = offset + len(line)  # body starts *after* the heading line
            offset += len(line)
        _append_if_nonblank(section_heading_path, section_start, offset)

        if not sections:
            logger.debug("no headings found, falling back to fixed-size chunking")
            return self._fixed.chunk(document)

        chunks: list[Chunk] = []
        for heading_path, start, end in sections:
            section_text = document.text[start:end]
            section_chunks = self._fixed.chunk(
                document,
                heading_path=heading_path,
                text=section_text,
                base_offset=start,
                start_index=len(chunks),
            )
            chunks.extend(section_chunks)
        return chunks


def chunk_document(
    document: Document,
    strategy: ChunkingStrategy,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Chunk `document` per `strategy`."""
    if strategy is ChunkingStrategy.STRUCTURAL:
        return StructuralChunker(chunk_size, chunk_overlap).chunk(document)
    return FixedSizeChunker(chunk_size, chunk_overlap).chunk(document)
