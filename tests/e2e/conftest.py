"""
E2E test fixtures for the RAG-Agent web UI.

Strategy
--------
* We serve ``web/index.html`` from a lightweight Python HTTP server so the
  browser's fetch() calls go to real localhost URLs (no file:// quirks with
  cookies / relative paths).
* The FastAPI backend is **not** started.  Instead we intercept every
  ``/api/v1/…`` route via Playwright's ``page.route()`` so tests are fast,
  fully offline, and deterministic.
"""

from __future__ import annotations

import pathlib
import threading
from collections.abc import Generator
from http.server import HTTPServer, SimpleHTTPRequestHandler
from typing import Any

import pytest
from playwright.sync_api import Browser, BrowserContext, Page, Route, sync_playwright

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
WEB_DIR = pathlib.Path(__file__).parents[2] / "web"


class _SilentHandler(SimpleHTTPRequestHandler):
    """Serve files from WEB_DIR without printing access logs."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def log_message(self, *_: object) -> None:  # noqa: ANN002
        pass  # suppress output


def _find_free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("", 0))
        return int(s.getsockname()[1])


# ---------------------------------------------------------------------------
# Session-scoped HTTP server
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def web_server() -> Generator[str, None, None]:
    """Start a local HTTP server for web/ and return its base URL."""
    port = _find_free_port()
    server = HTTPServer(("127.0.0.1", port), _SilentHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()


# ---------------------------------------------------------------------------
# Playwright browser (session) + context / page (function-scoped)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def browser() -> Generator[Browser, None, None]:
    with sync_playwright() as pw:
        b: Browser = pw.chromium.launch(headless=True)
        yield b
        b.close()


@pytest.fixture()
def context(browser: Browser) -> Generator[BrowserContext, None, None]:
    ctx = browser.new_context()
    # Wipe localStorage between tests so conversations don't bleed over.
    yield ctx
    ctx.close()


@pytest.fixture()
def page(context: BrowserContext, web_server: str) -> Generator[Page, None, None]:
    p = context.new_page()
    p.goto(web_server)
    yield p
    p.close()


# ---------------------------------------------------------------------------
# Convenience: a page with the chat API mocked to return a simple SSE stream
# ---------------------------------------------------------------------------
SSE_RESPONSE = (
    'data: {"type":"token","data":"Hello"}\n\n'
    'data: {"type":"token","data":" world"}\n\n'
    'data: {"type":"done","data":{"answer":"Hello world",'
    '"sources":["doc1.pdf"],"thread_id":"thread-abc"}}\n\n'
)


@pytest.fixture()
def page_with_mock_api(context: BrowserContext, web_server: str) -> Generator[Page, None, None]:
    """
    Like ``page`` but all /api/v1/ routes are intercepted:

    * POST /api/v1/chat/stream  → SSE stream with a short answer
    * POST /api/v1/ingest/upload → JSON success response
    * Everything else           → 200 OK empty JSON
    """
    p = context.new_page()

    def _handle_chat(route: Route) -> None:
        route.fulfill(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
            },
            body=SSE_RESPONSE,
        )

    def _handle_upload(route: Route) -> None:
        route.fulfill(
            status=200,
            headers={"Content-Type": "application/json"},
            body='{"files":2,"collection":"test-col"}',
        )

    def _handle_default(route: Route) -> None:
        route.fulfill(status=200, headers={"Content-Type": "application/json"}, body="{}")

    # Register broadest pattern first so that more-specific patterns
    # (registered later) win — Playwright uses LIFO route priority.
    p.route("**/api/v1/**", _handle_default)
    p.route("**/api/v1/ingest/upload", _handle_upload)
    p.route("**/api/v1/chat/stream", _handle_chat)

    p.goto(web_server)
    yield p
    p.close()
