"""
FastAPI application — production-ready entrypoint.

Features:
  • Per-request ID tracking (X-Request-ID header, bound to every log line)
  • Request timing (X-Process-Time response header)
  • Security response headers (X-Content-Type-Options, X-Frame-Options, etc.)
  • CORS — configurable via CORS_ORIGINS in .env
  • Per-API-key rate limiting via SlowAPI
  • Structured JSON logging in production, pretty console in development
  • LangSmith tracing (opt-in via LANGSMITH_API_KEY)
  • Rich OpenAPI docs (Swagger UI + ReDoc) with auth description
  • Startup validation: config checks + component warm-up
  • Consistent error response schema for all error types

Run:
    uvicorn src.api.main:app --reload --port 8000
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from src.api.routes import router
from src.config import settings
from src.core.exceptions import RagAgentError
from src.core.llamaindex_setup import setup_llamaindex
from src.core.logging import setup_logging
from src.core.tracing import setup_langsmith
from src.tools.mcp_client import load_mcp_tools
from src.tools.registry import register_mcp_tools

logger = structlog.get_logger()

# ── Rate limiting ──────────────────────────────────────────────────────────────


def _rate_limit_key(request: Request) -> str:
    """
    Bucket rate limits by X-API-Key (per authenticated client) falling back to
    remote IP for unauthenticated endpoints such as /health and /version.
    """
    return request.headers.get("x-api-key") or get_remote_address(request)


limiter = Limiter(key_func=_rate_limit_key, default_limits=[settings.rate_limit])


# ── Middleware ─────────────────────────────────────────────────────────────────


class RequestIDMiddleware(BaseHTTPMiddleware):
    """
    Generate (or propagate) a unique request ID for every inbound request.

    - Reads X-Request-ID from the incoming headers if present; otherwise
      generates a new UUID4.
    - Binds the ID to the structlog context so every log line within the
      request carries ``request_id``.
    - Echoes the ID back in the X-Request-ID response header for tracing.
    """

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        structlog.contextvars.bind_contextvars(request_id=request_id)
        try:
            response = await call_next(request)
        finally:
            structlog.contextvars.unbind_contextvars("request_id")
        response.headers["X-Request-ID"] = request_id
        return response


class TimingMiddleware(BaseHTTPMiddleware):
    """Add an X-Process-Time header (seconds, 4 d.p.) to every response."""

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - start
        response.headers["X-Process-Time"] = f"{elapsed:.4f}"
        return response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """
    Inject defensive HTTP response headers.

    These do not substitute for network-level controls but provide cheap
    defence-in-depth for browser-based consumers.
    """

    _HEADERS: dict[str, str] = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "X-XSS-Protection": "1; mode=block",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "Cache-Control": "no-store",
    }

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        for header, value in self._HEADERS.items():
            response.headers.setdefault(header, value)
        return response


# ── Lifespan ───────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ANN201
    """
    Application lifespan handler.

    Startup:
      1. Configure structured logging.
      2. Enable LangSmith tracing (if key present).
      3. Warm-up LlamaIndex globals (embeddings model, LLM, chunking).
      4. Load public MCP server tools and merge them into the agent's tool set.
      5. Log configuration summary.

    Shutdown:
      - Emit a clean shutdown log line (useful for tracking restarts).
    """
    setup_logging()
    setup_langsmith()
    setup_llamaindex()

    # Load MCP tools and register them. Degrade to the knowledge-base-only tool
    # set if MCP loading fails so the service still boots when servers are down.
    mcp_tool_count = 0
    try:
        mcp_tools = await load_mcp_tools()
        register_mcp_tools(mcp_tools)
        mcp_tool_count = len(mcp_tools)
    except Exception as exc:  # noqa: BLE001 — never block startup on MCP
        logger.warning("mcp_startup_failed", error=str(exc))

    # Compile the agent graph with its async checkpointer now (inside the running
    # loop) so the first chat request doesn't pay the build cost.
    from src.graph.graph import get_app_async

    await get_app_async()

    logger.info(
        "app_startup",
        env=settings.app_env,
        vector_backend=settings.vector_backend,
        rate_limit=settings.rate_limit,
        tracing=bool(settings.langsmith_api_key),
        memory_encrypted=bool(settings.memory_encryption_key),
        mcp_enabled=settings.mcp_enabled,
        mcp_tools=mcp_tool_count,
    )
    yield
    logger.info("app_shutdown")


# ── Error response helper ──────────────────────────────────────────────────────


def _error_response(status_code: int, detail: str, error_type: str = "error") -> JSONResponse:
    """Return a consistent error JSON shape across all error handlers."""
    return JSONResponse(
        status_code=status_code,
        content={"detail": detail, "error_type": error_type},
    )


# ── Application factory ────────────────────────────────────────────────────────


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    app = FastAPI(
        title="RAG Agent API",
        version="0.1.0",
        description=(
            "LangGraph-powered RAG agent with LlamaIndex retrieval.\n\n"
            "## Authentication\n"
            "All endpoints except `/health` and `/version` require an `X-API-Key` header.\n\n"
            "## Rate Limiting\n"
            f"Default limit: **{settings.rate_limit}** per authenticated API key.\n\n"
            "## Thread Management\n"
            "Pass `thread_id` in `/chat` requests to continue a conversation. "
            "Omit it to start a new thread (a fresh UUID is returned)."
        ),
        contact={
            "name": "RAG Agent",
            "url": "https://github.com/your-org/rag-agent",
        },
        license_info={"name": "MIT"},
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # ── Middleware (order matters: outermost = first to process request) ────────
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(TimingMiddleware)
    app.add_middleware(RequestIDMiddleware)

    # CORS — tighten ALLOW_ORIGINS via env in production
    cors_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    # Rate limiting
    app.state.limiter = limiter
    app.add_middleware(SlowAPIMiddleware)

    # ── Exception handlers ─────────────────────────────────────────────────────

    @app.exception_handler(RateLimitExceeded)
    async def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
        return _error_response(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Rate limit exceeded. Please slow down.",
            "rate_limit_exceeded",
        )

    @app.exception_handler(RagAgentError)
    async def app_error_handler(request: Request, exc: RagAgentError) -> JSONResponse:
        logger.error("app_error", error=str(exc), error_type=type(exc).__name__, exc_info=True)
        return _error_response(
            status.HTTP_400_BAD_REQUEST,
            str(exc),
            type(exc).__name__,
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "unhandled_error",
            error=str(exc),
            error_type=type(exc).__name__,
            path=str(request.url),
            exc_info=True,
        )
        return _error_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "An unexpected internal error occurred.",
            "internal_server_error",
        )

    # ── Routes ────────────────────────────────────────────────────────────────
    app.include_router(router, prefix="/api/v1")

    # ── Static chat UI ─────────────────────────────────────────────────────────
    # Mounted last so explicit routes (/docs, /api/v1/...) keep priority and the
    # single-page UI serves as the catch-all at "/".
    web_dir = Path(__file__).resolve().parents[2] / "web"
    if web_dir.exists():
        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")

    return app


app = create_app()
