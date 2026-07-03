"""
API routes: chat (agent), thread management, ingest (knowledge base), health, version.

All mutating endpoints require the X-API-Key header.
Rate limiting is applied globally via SlowAPIMiddleware in main.py.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status

from src.api.auth import require_api_key
from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    ThreadDeleteResponse,
    VersionResponse,
)
from src.config import settings
from src.graph.checkpointer import run_turn
from src.graph.graph import get_app
from src.ingestion.llamaindex_pipeline import ingest_directory
from src.memory.entity_memory import EntityMemory

logger = structlog.get_logger()
router = APIRouter()

# Compile the graph once at import time.
_app = get_app()

# Directories that the ingest endpoint is allowed to read from.
_ALLOWED_INGEST_ROOTS: tuple[Path, ...] = (Path("data").resolve(),)


# ── Helpers ────────────────────────────────────────────────────────────────────


def _key_hint(api_key: str) -> str:
    """Return first 12 hex chars of SHA-256(key) for audit logs — not plaintext."""
    return hashlib.sha256(api_key.encode()).hexdigest()[:12]


def _validate_ingest_path(directory: str) -> Path:
    """
    Resolve *directory* and confirm it sits inside an allowed root.

    Raises HTTP 400 if the path escapes every allowed root, preventing
    directory-traversal attacks (e.g. ``../../etc/passwd``).
    """
    try:
        resolved = Path(directory).resolve()
    except (ValueError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid directory path: {exc}",
        ) from exc

    for root in _ALLOWED_INGEST_ROOTS:
        try:
            resolved.relative_to(root)
            return resolved
        except ValueError:
            continue

    allowed = ", ".join(str(r) for r in _ALLOWED_INGEST_ROOTS)
    logger.warning("ingest_path_rejected", requested=str(resolved), allowed_roots=allowed)
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=(
            f"Directory '{directory}' is outside the permitted ingest roots ({allowed}). "
            "Only paths inside these directories are allowed."
        ),
    )


# ── Utility endpoints ──────────────────────────────────────────────────────────


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["Ops"],
)
async def health() -> HealthResponse:
    """Returns service status. No authentication required."""
    return HealthResponse(
        status="ok",
        env=settings.app_env,
        vector_backend=settings.vector_backend,
    )


@router.get(
    "/version",
    response_model=VersionResponse,
    summary="Version info",
    tags=["Ops"],
)
async def version() -> VersionResponse:
    """Returns build version and feature flags. No authentication required."""
    return VersionResponse(
        version="0.1.0",
        env=settings.app_env,
        features={
            "memory_encrypted": bool(settings.memory_encryption_key),
            "langsmith_tracing": bool(settings.langsmith_api_key),
            "vector_backend": settings.vector_backend,
            "human_in_the_loop": False,  # read from cfg in a future version
            "mcp_enabled": settings.mcp_enabled,
        },
    )


# ── Chat endpoint ──────────────────────────────────────────────────────────────


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Run one agent turn",
    tags=["Agent"],
)
async def chat(
    request: Request,
    body: ChatRequest,
    x_api_key: str = Depends(require_api_key),
) -> ChatResponse:
    """
    Send a message to the agent and get a response.

    - Pass **thread_id** to continue an existing conversation; omit it to start fresh.
    - The agent searches the knowledge base, reasons over it, and returns a grounded answer.
    - `guardrail_triggered` is `true` when the input was blocked before reaching the LLM.
    """
    hint = _key_hint(x_api_key)
    logger.info(
        "audit_chat_request",
        key_hint=hint,
        thread_id=body.thread_id,
        message_len=len(body.message),
    )
    result = await run_turn(_app, body.message, thread_id=body.thread_id)
    logger.info(
        "audit_chat_response",
        key_hint=hint,
        thread_id=result["thread_id"],
        answer_len=len(result.get("answer", "")),
        sources_count=len(result.get("sources", [])),
        guardrail_triggered=result.get("guardrail_triggered", False),
    )
    return ChatResponse(**result)


# ── Thread management ──────────────────────────────────────────────────────────


@router.delete(
    "/threads/{thread_id}",
    response_model=ThreadDeleteResponse,
    summary="Clear thread memory",
    tags=["Threads"],
    dependencies=[Depends(require_api_key)],
)
async def delete_thread(
    thread_id: str,
    x_api_key: str = Depends(require_api_key),
) -> ThreadDeleteResponse:
    """
    Clear the entity memory for a specific conversation thread.

    This removes the persisted key/value facts for the thread but does **not**
    delete the LangGraph SQLite checkpoint (conversation message history).
    """
    memory = EntityMemory(thread_id)
    memory.clear()
    logger.info("audit_thread_deleted", key_hint=_key_hint(x_api_key), thread_id=thread_id)
    return ThreadDeleteResponse(thread_id=thread_id, status="cleared")


# ── Ingestion endpoint ─────────────────────────────────────────────────────────


@router.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Ingest documents into the knowledge base",
    tags=["Knowledge Base"],
)
async def ingest(
    request: Request,
    body: IngestRequest,
    x_api_key: str = Depends(require_api_key),
) -> IngestResponse:
    """
    Ingest a directory of documents into the vector knowledge base.

    - The **directory** must be inside the permitted ingest root (`data/`).
    - Attempts to traverse outside it (e.g. `../../etc`) are rejected with HTTP 400.
    - Documents are chunked, embedded, and stored in the configured vector backend.
    """
    safe_path = _validate_ingest_path(body.directory)
    hint = _key_hint(x_api_key)
    logger.info(
        "audit_ingest_request",
        key_hint=hint,
        path=str(safe_path),
        collection=body.collection,
    )
    ingest_directory(str(safe_path), collection=body.collection)
    return IngestResponse(status="ingested", collection=body.collection)
