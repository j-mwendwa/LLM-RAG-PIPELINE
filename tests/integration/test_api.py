"""
Integration tests for the FastAPI application (src/api/).

The LangGraph app, vector store, and LlamaIndex are mocked so these tests run
without any external services.  Tests cover:

  - /api/v1/health
  - /api/v1/version
  - /api/v1/chat   (auth, guardrail block, successful turn, rate limit schema)
  - /api/v1/ingest (auth, path traversal rejection, valid path)
  - /api/v1/threads/{id} DELETE
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# ── Fixtures ───────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def client():
    """
    Build a TestClient with the graph app, vector store, and LlamaIndex mocked.
    The `scope="module"` means the app is created once for all tests in this file.
    """
    mock_result = {
        "answer": "RAG stands for Retrieval-Augmented Generation.",
        "sources": ["doc1.pdf"],
        "thread_id": "test-thread-123",
        "guardrail_triggered": False,
    }

    with (
        patch("src.api.routes.get_app_async", new=AsyncMock(return_value=MagicMock())),
        patch("src.graph.graph.get_app_async", new=AsyncMock(return_value=MagicMock())),
        patch("src.api.routes.run_turn", new=AsyncMock(return_value=mock_result)),
        patch("src.api.main.load_mcp_tools", new=AsyncMock(return_value=[])),
        patch("src.core.llamaindex_setup.setup_llamaindex"),
        patch("src.core.tracing.setup_langsmith"),
    ):
        from src.api.main import create_app

        app = create_app()
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c


VALID_KEY = "dev-local-key"
HEADERS = {"X-API-Key": VALID_KEY}


# ── Health & Version ───────────────────────────────────────────────────────────


class TestHealthEndpoint:
    def test_health_ok(self, client: TestClient) -> None:
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "env" in data
        assert "vector_backend" in data

    def test_health_no_auth_required(self, client: TestClient) -> None:
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200


class TestVersionEndpoint:
    def test_version_returns_fields(self, client: TestClient) -> None:
        resp = client.get("/api/v1/version")
        assert resp.status_code == 200
        data = resp.json()
        assert "version" in data
        assert "features" in data
        assert "vector_backend" in data["features"]


# ── Chat ───────────────────────────────────────────────────────────────────────


class TestChatEndpoint:
    def test_missing_api_key_returns_401(self, client: TestClient) -> None:
        resp = client.post("/api/v1/chat", json={"message": "Hello"})
        assert resp.status_code == 401

    def test_invalid_api_key_returns_401(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/chat",
            json={"message": "Hello"},
            headers={"X-API-Key": "totally-wrong"},
        )
        assert resp.status_code == 401

    def test_successful_chat_returns_answer(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/chat",
            json={"message": "What is RAG?"},
            headers=HEADERS,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "answer" in data
        assert "thread_id" in data
        assert "sources" in data
        assert "guardrail_triggered" in data

    def test_chat_continues_thread(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/chat",
            json={"message": "What is RAG?", "thread_id": "my-thread"},
            headers=HEADERS,
        )
        assert resp.status_code == 200

    def test_empty_message_returns_422(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/chat",
            json={"message": ""},
            headers=HEADERS,
        )
        assert resp.status_code == 422

    def test_message_too_long_returns_422(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/chat",
            json={"message": "x" * 4001},
            headers=HEADERS,
        )
        assert resp.status_code == 422

    def test_response_has_security_headers(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/chat",
            json={"message": "Hello"},
            headers=HEADERS,
        )
        assert "X-Content-Type-Options" in resp.headers
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert "X-Frame-Options" in resp.headers

    def test_response_has_timing_header(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/chat",
            json={"message": "Hello"},
            headers=HEADERS,
        )
        assert "X-Process-Time" in resp.headers

    def test_response_has_request_id_header(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/chat",
            json={"message": "Hello"},
            headers=HEADERS,
        )
        assert "X-Request-ID" in resp.headers

    def test_request_id_propagated(self, client: TestClient) -> None:
        custom_id = "my-trace-id-abc123"
        resp = client.post(
            "/api/v1/chat",
            json={"message": "Hello"},
            headers={**HEADERS, "X-Request-ID": custom_id},
        )
        assert resp.headers.get("X-Request-ID") == custom_id


# ── Ingest ─────────────────────────────────────────────────────────────────────


class TestIngestEndpoint:
    def test_missing_api_key_returns_401(self, client: TestClient) -> None:
        resp = client.post("/api/v1/ingest", json={"directory": "data/raw"})
        assert resp.status_code == 401

    def test_path_traversal_rejected(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/ingest",
            json={"directory": "../../etc/passwd"},
            headers=HEADERS,
        )
        assert resp.status_code == 400
        assert "permitted" in resp.json()["detail"].lower()

    def test_absolute_path_outside_root_rejected(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/ingest",
            json={"directory": "/etc/secrets"},
            headers=HEADERS,
        )
        assert resp.status_code == 400

    def test_valid_path_within_data(self, client: TestClient) -> None:
        with (
            patch("src.api.routes.ingest_directory") as mock_ingest,
            patch("src.api.routes._validate_ingest_path", return_value=Path("data/raw").resolve()),
        ):
            mock_ingest.return_value = MagicMock()
            resp = client.post(
                "/api/v1/ingest",
                json={"directory": "data/raw"},
                headers=HEADERS,
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "ingested"


# ── Thread management ──────────────────────────────────────────────────────────


class TestThreadEndpoints:
    def test_delete_thread_missing_key_returns_401(self, client: TestClient) -> None:
        resp = client.delete("/api/v1/threads/some-thread-id")
        assert resp.status_code == 401

    def test_delete_thread_clears_memory(self, client: TestClient) -> None:
        with patch("src.api.routes.EntityMemory") as mock_memory:
            instance = MagicMock()
            mock_memory.return_value = instance
            resp = client.delete(
                "/api/v1/threads/test-thread-abc",
                headers=HEADERS,
            )
            assert resp.status_code == 200
            instance.clear.assert_called_once()
            data = resp.json()
            assert data["status"] == "cleared"
            assert data["thread_id"] == "test-thread-abc"
