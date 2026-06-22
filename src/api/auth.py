"""API-key authentication dependency."""
from __future__ import annotations

import structlog
from fastapi import Header, HTTPException, status

from src.config import settings

logger = structlog.get_logger()


async def require_api_key(x_api_key: str | None = Header(default=None)) -> str:
    """FastAPI dependency — validate the X-API-Key header against allowed keys."""
    if not x_api_key or x_api_key not in settings.allowed_api_keys:
        logger.warning("auth_rejected", provided=bool(x_api_key))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key (set the X-API-Key header).",
        )
    return x_api_key
