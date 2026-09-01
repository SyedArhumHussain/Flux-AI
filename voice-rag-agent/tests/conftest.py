"""Shared pytest fixtures."""

import pytest
from fastapi.testclient import TestClient

from voice_rag.main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)
