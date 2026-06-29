"""API routes: chat (agent), ingest (knowledge base), health."""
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
)
from src.config import settings
from src.graph.checkpointer import run_turn
from src.graph.graph import get_app
from src.ingestion.llamaindex_pipeline import ingest_directory

logger = structlog.get_logger()
router = APIRouter()

# Compile the graph once at import time.
_app = get_app()

# Directories that the ingest endpoint is allowed to read from.
# All paths are resolved to absolute form at validation time.
_ALLOWED_INGEST_ROOTS: tuple[Path, ...] = (
    Path("data").resolve(),
)


def _validate_ingest_path(directory: str) -> Path:
    """
    Resolve *directory* and confirm it sits inside an allowed root.

    Raises HTTP 400 if the path is outside every allowed root, preventing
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
            return resolved          # path is safe
        except ValueError:
            continue

    allowed = ", ".join(str(r) for r in _ALLOWED_INGEST_ROOTS)
    logger.warning(
        "ingest_path_rejected",
        requested=str(resolved),
        allowed_roots=allowed,
    )
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=(
            f"Directory '{directory}' is outside the permitted ingest roots "
            f"({allowed}). Only paths inside these directories are allowed."
        ),
    )


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok", env=settings.app_env, vector_backend=settings.vector_backend
    )


@router.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
async def chat(request: Request, body: ChatRequest, x_api_key: str = Depends(require_api_key)) -> ChatResponse:
    """Run one agent turn. Rate limit is applied via the limiter middleware."""
    # Audit log: hash the key so it's traceable but not stored in plaintext.
    key_hint = hashlib.sha256(x_api_key.encode()).hexdigest()[:12]
    logger.info(
        "audit_chat_request",
        key_hint=key_hint,
        thread_id=body.thread_id,
        message_len=len(body.message),
    )
    result = run_turn(_app, body.message, thread_id=body.thread_id)
    logger.info(
        "audit_chat_response",
        key_hint=key_hint,
        thread_id=result["thread_id"],
        answer_len=len(result.get("answer", "")),
        sources_count=len(result.get("sources", [])),
    )
    return ChatResponse(**result)


@router.post("/ingest", response_model=IngestResponse, dependencies=[Depends(require_api_key)])
async def ingest(request: Request, body: IngestRequest, x_api_key: str = Depends(require_api_key)) -> IngestResponse:
    """
    Ingest a directory of documents into the knowledge base.

    The directory must be inside an allowed root (default: ``data/``).
    Attempts to traverse outside it are rejected with HTTP 400.
    """
    safe_path = _validate_ingest_path(body.directory)
    key_hint = hashlib.sha256(x_api_key.encode()).hexdigest()[:12]
    logger.info(
        "audit_ingest_request",
        key_hint=key_hint,
        path=str(safe_path),
        collection=body.collection,
    )
    ingest_directory(str(safe_path), collection=body.collection)
    return IngestResponse(status="ingested", collection=body.collection)
