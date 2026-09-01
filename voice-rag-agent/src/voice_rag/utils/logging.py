"""Structured logging setup.

Uses stdlib `logging` with a structlog-style key=value console renderer.
Kept intentionally minimal for the foundation phase — real span/trace
correlation (per LiveKit session, per turn) lands in Phase 1 alongside the
voice pipeline, so latency stages can be traced end to end.
"""

import logging
import sys

_CONFIGURED = False


def configure_logging(level: str = "INFO") -> None:
    """Idempotently configure root logging for the process."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s :: %(message)s",
        stream=sys.stdout,
    )
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger, e.g. get_logger(__name__)."""
    return logging.getLogger(name)
