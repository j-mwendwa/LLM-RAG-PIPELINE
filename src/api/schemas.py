"""Pydantic request/response models for the API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=4_000,
        description="The user's question (max 4 000 chars, ~1 000 tokens).",
    )
    thread_id: str | None = Field(None, description="Conversation thread to continue.")


class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list)
    thread_id: str
    guardrail_triggered: bool = Field(
        False, description="True when the input was blocked by the input guardrail."
    )


class IngestRequest(BaseModel):
    directory: str = Field("data/raw", description="Directory of documents to ingest.")
    collection: str | None = Field(None, description="Target collection name.")


class IngestResponse(BaseModel):
    status: str
    collection: str | None = None
    files: int | None = Field(None, description="Number of files ingested (upload endpoint only).")


class HealthResponse(BaseModel):
    status: str
    env: str
    vector_backend: str


class VersionResponse(BaseModel):
    version: str
    env: str
    features: dict[str, object]


class ThreadDeleteResponse(BaseModel):
    thread_id: str
    status: str
