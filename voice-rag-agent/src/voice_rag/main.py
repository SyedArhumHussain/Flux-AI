"""Application entry point.

Foundation phase: a minimal FastAPI app exposing health/readiness routes.
The LiveKit voice worker entry point (a separate process, per LiveKit
Agents convention) is added in Phase 1 — see docs/development/voice_development.md.

Run locally:
    uvicorn voice_rag.main:app --reload
or:
    python -m voice_rag.main
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from voice_rag import __version__
from voice_rag.api.routes import router
from voice_rag.config import get_settings
from voice_rag.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info(
        "starting voice-rag-agent version=%s env=%s", __version__, settings.app_env
    )
    yield
    logger.info("shutting down voice-rag-agent")


app = FastAPI(
    title="Voice-RAG Agent",
    version=__version__,
    lifespan=lifespan,
)
app.include_router(router)


def run() -> None:
    """Console-script entry point (`voice-rag`) and `python -m voice_rag.main`."""
    settings = get_settings()
    uvicorn.run(
        "voice_rag.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.app_env == "development",
    )


if __name__ == "__main__":
    run()
