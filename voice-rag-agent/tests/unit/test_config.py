from voice_rag.config import Settings, get_settings


def test_settings_defaults(monkeypatch):
    monkeypatch.delenv("APP_ENV", raising=False)
    settings = Settings(_env_file=None)
    assert settings.app_env == "development"
    assert settings.llm_provider == "anthropic"
    assert settings.latency_budget_total_ttfa_ms == 500


def test_latency_budgets_view():
    settings = Settings(_env_file=None)
    budgets = settings.latency_budgets
    assert budgets.total_ttfa_ms == 500
    assert (
        budgets.stt_final_transcript_ms
        + budgets.router_ms
        + budgets.retrieval_ms
        + budgets.llm_ttft_ms
        + budgets.tts_ttfb_ms
        <= budgets.total_ttfa_ms
    )


def test_get_settings_is_cached():
    assert get_settings() is get_settings()
