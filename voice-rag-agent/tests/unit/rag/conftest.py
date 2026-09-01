"""Shared fixtures for `tests/unit/rag`."""

from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "rag"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture
def sample_doc_paths(fixtures_dir: Path) -> list[Path]:
    return [
        fixtures_dir / "latency_budgets.md",
        fixtures_dir / "hybrid_rag.md",
        fixtures_dir / "livekit_transport.md",
        fixtures_dir / "coffee.txt",
    ]
