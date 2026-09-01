"""Document ingestion: parse source files into `Document`s.

Supports plain text and Markdown natively (stdlib only). HTML is supported
via stdlib `html.parser`. PDF is supported via `pypdf`, imported lazily so
the core pipeline stays dependency-free unless a caller actually parses a
PDF (install with `pip install -e ".[rag]"`).
"""

from __future__ import annotations

import re
import uuid
from html.parser import HTMLParser as _StdHTMLParser
from pathlib import Path
from typing import Protocol

from voice_rag.rag.types import Document
from voice_rag.utils.logging import get_logger

logger = get_logger(__name__)


class UnsupportedDocumentError(ValueError):
    """Raised when a file extension has no registered parser."""


class DocumentParser(Protocol):
    """Contract every format-specific parser satisfies."""

    def parse(self, path: Path) -> str:
        """Return the extracted plain/markdown text for `path`."""
        ...


class TextParser:
    """Reads a file as UTF-8 plain text."""

    def parse(self, path: Path) -> str:
        return path.read_text(encoding="utf-8", errors="replace")


class MarkdownParser:
    """Reads Markdown as-is, preserving headings for structural chunking."""

    def parse(self, path: Path) -> str:
        return path.read_text(encoding="utf-8", errors="replace")


class _HeadingAwareHTMLExtractor(_StdHTMLParser):
    """Strips HTML tags, converting <h1>-<h6> into Markdown-style headings
    so `StructuralChunker` can still recover a heading path from HTML
    sources."""

    _SKIP_TAGS = {"script", "style"}

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []
        self._skip_depth = 0
        self._heading_level: int | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
        elif re.fullmatch(r"h[1-6]", tag):
            self._heading_level = int(tag[1])
            self._parts.append("\n" + "#" * self._heading_level + " ")
        elif tag in {"p", "br", "li", "div"}:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif re.fullmatch(r"h[1-6]", tag):
            self._heading_level = None
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        text = "".join(self._parts)
        # Collapse runs of blank lines left over from tag stripping.
        return re.sub(r"\n{3,}", "\n\n", text).strip()


class HTMLParser:
    """Strips HTML tags down to headings + plain text."""

    def parse(self, path: Path) -> str:
        extractor = _HeadingAwareHTMLExtractor()
        extractor.feed(path.read_text(encoding="utf-8", errors="replace"))
        return extractor.get_text()


class PdfParser:
    """Extracts text per page via `pypdf` (lazy import)."""

    def parse(self, path: Path) -> str:
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover - exercised only without pypdf
            raise ImportError(
                "Parsing PDFs requires the 'pypdf' package. "
                "Install it with: pip install -e '.[rag]'"
            ) from exc

        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)


_PARSERS: dict[str, DocumentParser] = {
    ".txt": TextParser(),
    ".md": MarkdownParser(),
    ".markdown": MarkdownParser(),
    ".html": HTMLParser(),
    ".htm": HTMLParser(),
    ".pdf": PdfParser(),
}


def parse_document(path: str | Path) -> Document:
    """Parse a single file into a `Document`.

    Raises `FileNotFoundError` if `path` doesn't exist and
    `UnsupportedDocumentError` if its extension has no registered parser.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such document: {path}")

    parser = _PARSERS.get(path.suffix.lower())
    if parser is None:
        raise UnsupportedDocumentError(
            f"No parser registered for extension {path.suffix!r} ({path}). "
            f"Supported: {sorted(_PARSERS)}"
        )

    text = parser.parse(path)
    return Document(
        id=str(uuid.uuid5(uuid.NAMESPACE_URL, str(path.resolve()))),
        source=str(path),
        text=text,
        metadata={"format": path.suffix.lower().lstrip("."), "path": str(path)},
    )


def parse_documents(paths: list[str | Path]) -> tuple[list[Document], list[str]]:
    """Parse many files, skipping (and logging) any that fail rather than
    aborting the whole batch. Returns `(documents, skipped_paths)`."""
    documents: list[Document] = []
    skipped: list[str] = []
    for path in paths:
        try:
            documents.append(parse_document(path))
        except (FileNotFoundError, UnsupportedDocumentError, ImportError, OSError) as exc:
            logger.warning("skipping document path=%s error=%s", path, exc)
            skipped.append(str(path))
    return documents, skipped
