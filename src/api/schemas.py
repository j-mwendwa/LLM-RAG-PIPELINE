"""Pydantic request/response models for the API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="The user's question.")
    thread_id: str | None = Field(None, description="Conversation thread to continue.")


class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list)
    thread_id: str


class IngestRequest(BaseModel):
    directory: str = Field("data/raw", description="Directory of documents to ingest.")
    collection: str | None = Field(None, description="Target collection name.")


class IngestResponse(BaseModel):
    status: str
    collection: str | None = None


class HealthResponse(BaseModel):
    status: str
    env: str
    vector_backend: str
