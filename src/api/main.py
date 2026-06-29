"""
FastAPI application entrypoint.

Wires logging, LangSmith tracing, LlamaIndex globals, rate limiting, and routes.
Run with: uvicorn src.api.main:app --reload
"""
from __future__ import annotations

from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from src.api.routes import router
from src.config import settings
from src.core.exceptions import RagAgentError
from src.core.llamaindex_setup import setup_llamaindex
from src.core.logging import setup_logging
from src.core.tracing import setup_langsmith

logger = structlog.get_logger()


def _rate_limit_key(request: Request) -> str:
    """
    Use the X-API-Key header as the rate-limit bucket so each authenticated
    client gets its own independent quota. Falls back to remote IP for
    unauthenticated endpoints (e.g. /health).
    """
    return request.headers.get("x-api-key") or get_remote_address(request)


limiter = Limiter(key_func=_rate_limit_key, default_limits=[settings.rate_limit])


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ANN201
    setup_logging()
    setup_langsmith()
    setup_llamaindex()
    logger.info("app_startup", env=settings.app_env, backend=settings.vector_backend)
    yield
    logger.info("app_shutdown")


app = FastAPI(title="rag-agent", version="0.1.0", lifespan=lifespan)
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded."})


@app.exception_handler(RagAgentError)
async def app_error_handler(request: Request, exc: RagAgentError) -> JSONResponse:
    logger.error("app_error", error=str(exc), type=type(exc).__name__)
    return JSONResponse(status_code=400, content={"detail": str(exc)})


app.include_router(router)
