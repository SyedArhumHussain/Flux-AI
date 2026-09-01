from pathlib import Path

import pytest

from voice_rag.rag.parsing import (
    UnsupportedDocumentError,
    parse_document,
    parse_documents,
)


def test_parse_txt_document(fixtures_dir: Path):
    doc = parse_document(fixtures_dir / "coffee.txt")
    assert "coffee" in doc.text.lower()
    assert doc.source == str(fixtures_dir / "coffee.txt")
    assert doc.metadata["format"] == "txt"


def test_parse_markdown_preserves_headings(fixtures_dir: Path):
    doc = parse_document(fixtures_dir / "latency_budgets.md")
    assert "# Latency Budgets" in doc.text
    assert "## Critical Path Stages" in doc.text


def test_parse_document_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        parse_document(tmp_path / "does-not-exist.md")


def test_parse_document_unsupported_extension_raises(tmp_path: Path):
    bad_file = tmp_path / "notes.docx"
    bad_file.write_text("hello")
    with pytest.raises(UnsupportedDocumentError):
        parse_document(bad_file)


def test_parse_document_ids_are_stable(fixtures_dir: Path):
    first = parse_document(fixtures_dir / "coffee.txt")
    second = parse_document(fixtures_dir / "coffee.txt")
    assert first.id == second.id


def test_parse_html_strips_tags_and_keeps_headings(tmp_path: Path):
    html_path = tmp_path / "page.html"
    html_path.write_text("<html><body><h1>Title</h1><p>Hello <b>world</b>.</p></body></html>")
    doc = parse_document(html_path)
    assert "<h1>" not in doc.text
    assert "# Title" in doc.text
    assert "Hello" in doc.text and "world" in doc.text


def test_parse_documents_skips_bad_paths_without_raising(fixtures_dir: Path, tmp_path: Path):
    documents, skipped = parse_documents(
        [
            fixtures_dir / "coffee.txt",
            tmp_path / "missing.txt",
        ]
    )
    assert len(documents) == 1
    assert str(tmp_path / "missing.txt") in skipped
