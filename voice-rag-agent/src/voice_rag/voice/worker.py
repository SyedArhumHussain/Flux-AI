"""The voice worker process entry point — a separate process from the
FastAPI HTTP process (`main.py`), per LiveKit Agents convention (see
`docs/development/voice_development.md`: the HTTP process issues room
tokens and handles webhooks; the worker joins rooms and runs the audio
pipeline).

Run locally (LiveKit CLI conventions — `dev` connects to
`LIVEKIT_URL`/`LIVEKIT_API_KEY`/`LIVEKIT_API_SECRET` from `.env` and
watches for jobs; `console` runs one call entirely in the local terminal,
no LiveKit server needed, useful for a quick manual smoke test once
STT/TTS are wired):

    python -m voice_rag.voice.worker dev
    python -m voice_rag.voice.worker console
"""

from __future__ import annotations

from livekit.agents import WorkerOptions, cli

from voice_rag.config import get_settings
from voice_rag.utils.logging import configure_logging, get_logger
from voice_rag.voice.entrypoint import entrypoint

logger = get_logger(__name__)


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("voice_worker_starting")
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            ws_url=settings.livekit_url,
            api_key=settings.livekit_api_key,
            api_secret=settings.livekit_api_secret,
        )
    )


if __name__ == "__main__":
    main()
