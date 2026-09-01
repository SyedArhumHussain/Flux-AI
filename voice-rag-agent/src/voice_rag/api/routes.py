"""HTTP API routes.

Foundation phase: health/readiness only. LiveKit room/token issuance and
session webhooks land in Phase 1 (see ROADMAP.md).
"""

from fastapi import APIRouter

from voice_rag import __version__

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe — process is up."""
    return {"status": "ok", "version": __version__}


@router.get("/ready")
async def ready() -> dict[str, str]:
    """Readiness probe — placeholder until dependency checks (vector DB,
    LiveKit, provider credentials) are wired up in Phase 1.
    """
    return {"status": "ready"}
