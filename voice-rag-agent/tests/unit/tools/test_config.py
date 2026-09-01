import pytest
from pydantic import ValidationError

from voice_rag.tools.config import ToolConfig


def test_defaults_are_valid():
    config = ToolConfig()
    assert config.tool_timeout_seconds > 0
    assert config.tool_max_retries >= 0


def test_defaults_fit_within_the_overall_timeout():
    """The worst-case arithmetic the default values are chosen from --
    see config.py's module docstring."""
    config = ToolConfig()
    worst_case = config.tool_timeout_seconds * (config.tool_max_retries + 1) + (
        config.tool_retry_backoff_seconds * config.tool_max_retries
    )
    assert worst_case <= config.tool_overall_timeout_seconds


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tool_timeout_seconds": 0},
        {"tool_timeout_seconds": -1},
        {"tool_max_retries": -1},
        {"tool_retry_backoff_seconds": -1},
        {"tool_overall_timeout_seconds": 0},
        {"tool_overall_timeout_seconds": 0.01, "tool_timeout_seconds": 0.5},
    ],
)
def test_rejects_invalid_values(kwargs):
    with pytest.raises(ValidationError):
        ToolConfig(**kwargs)


def test_from_env_reads_overrides(monkeypatch):
    monkeypatch.setenv("TOOL_TIMEOUT_SECONDS", "0.5")
    monkeypatch.setenv("TOOL_MAX_RETRIES", "3")
    monkeypatch.setenv("TOOL_RETRY_BACKOFF_SECONDS", "0.1")
    monkeypatch.setenv("TOOL_OVERALL_TIMEOUT_SECONDS", "3.0")

    config = ToolConfig.from_env()

    assert config.tool_timeout_seconds == 0.5
    assert config.tool_max_retries == 3
    assert config.tool_retry_backoff_seconds == 0.1
    assert config.tool_overall_timeout_seconds == 3.0


def test_from_env_falls_back_to_defaults_when_unset(monkeypatch):
    for var in (
        "TOOL_TIMEOUT_SECONDS",
        "TOOL_MAX_RETRIES",
        "TOOL_RETRY_BACKOFF_SECONDS",
        "TOOL_OVERALL_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(var, raising=False)
    assert ToolConfig.from_env() == ToolConfig()
