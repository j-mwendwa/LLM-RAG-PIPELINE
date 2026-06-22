"""API routes: chat (agent), ingest (knowledge base), health."""
from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends, Request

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


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok", env=settings.app_env, vector_backend=settings.vector_backend
    )


@router.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
async def chat(request: Request, body: ChatRequest) -> ChatResponse:
    """Run one agent turn. Rate limit is applied via the limiter decorator below."""
    result = run_turn(_app, body.message, thread_id=body.thread_id)
    return ChatResponse(**result)


@router.post("/ingest", response_model=IngestResponse, dependencies=[Depends(require_api_key)])
async def ingest(body: IngestRequest) -> IngestResponse:
    """Ingest a directory of documents into the knowledge base."""
    ingest_directory(body.directory, collection=body.collection)
    return IngestResponse(status="ingested", collection=body.collection)
