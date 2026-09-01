"""Unit test for `voice/worker.py:main()` — the process entry point.
`cli.run_app()` blocks forever running the real worker loop (it's the
thing that would actually connect to a LiveKit server), so it's the one
call faked here; everything upstream of it (settings, `WorkerOptions`
construction) runs for real.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from voice_rag.voice import worker as worker_module


def test_main_builds_worker_options_from_settings_and_runs_the_app(monkeypatch):
    fake_run_app = MagicMock()
    monkeypatch.setattr(worker_module.cli, "run_app", fake_run_app)
    monkeypatch.setenv("LIVEKIT_URL", "wss://example.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "key-123")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret-456")
    worker_module.get_settings.cache_clear()

    try:
        worker_module.main()
    finally:
        worker_module.get_settings.cache_clear()

    fake_run_app.assert_called_once()
    (options,), _ = fake_run_app.call_args
    assert options.entrypoint_fnc is worker_module.entrypoint
    assert options.ws_url == "wss://example.livekit.cloud"
    assert options.api_key == "key-123"
    assert options.api_secret == "secret-456"
