"""
Unit tests for src/tools/mcp_client.py.

The langchain-mcp-adapters client and any real MCP subprocess are never touched:
``_load_one`` is patched so we exercise only our own config translation,
secret injection, per-server isolation, and enablement gating.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.tools import BaseTool

from src.tools import mcp_client


def _fake_tool(name: str) -> BaseTool:
    tool = MagicMock(spec=BaseTool)
    tool.name = name
    return tool


def _settings(**overrides) -> MagicMock:
    """A Settings stand-in with mcp on and no secrets unless overridden."""
    s = MagicMock()
    s.mcp_enabled = overrides.pop("mcp_enabled", True)
    s.tavily_api_key = overrides.pop("tavily_api_key", None)
    s.brave_api_key = overrides.pop("brave_api_key", None)
    s.database_uri = overrides.pop("database_uri", None)
    return s


# ── Enablement gating ────────────────────────────────────────────────────────


class TestEnablementGating:
    async def test_returns_empty_when_settings_disabled(self):
        with (
            patch.object(mcp_client, "settings", _settings(mcp_enabled=False)),
            patch.object(mcp_client, "cfg", {"mcp": {"enabled": True, "servers": []}}),
        ):
            assert await mcp_client.load_mcp_tools() == []

    async def test_returns_empty_when_cfg_disabled(self):
        with (
            patch.object(mcp_client, "settings", _settings()),
            patch.object(mcp_client, "cfg", {"mcp": {"enabled": False, "servers": []}}),
        ):
            assert await mcp_client.load_mcp_tools() == []

    async def test_returns_empty_when_no_enabled_servers(self):
        cfg = {"mcp": {"enabled": True, "servers": [{"name": "x", "enabled": False}]}}
        with (
            patch.object(mcp_client, "settings", _settings()),
            patch.object(mcp_client, "cfg", cfg),
        ):
            assert await mcp_client.load_mcp_tools() == []


# ── Per-server isolation & aggregation ───────────────────────────────────────


class TestIsolation:
    async def test_one_failing_server_does_not_kill_others(self):
        cfg = {
            "mcp": {
                "enabled": True,
                "servers": [
                    {"name": "bad", "enabled": True, "transport": "stdio", "command": "nope"},
                    {"name": "good", "enabled": True, "transport": "stdio", "command": "ok"},
                ],
            }
        }

        async def load_side_effect(name, conn):
            if name == "bad":
                raise RuntimeError("binary not found")
            return [_fake_tool("good_search")]

        with (
            patch.object(mcp_client, "settings", _settings()),
            patch.object(mcp_client, "cfg", cfg),
            patch.object(mcp_client, "_load_one", side_effect=load_side_effect),
        ):
            tools = await mcp_client.load_mcp_tools()

        names = [t.name for t in tools]
        assert names == ["good_search"]  # healthy server's tools survive

    async def test_aggregates_tools_across_servers(self):
        cfg = {
            "mcp": {
                "enabled": True,
                "servers": [
                    {"name": "a", "enabled": True, "transport": "stdio", "command": "a"},
                    {"name": "b", "enabled": True, "transport": "stdio", "command": "b"},
                ],
            }
        }

        async def load_side_effect(name, conn):
            return [_fake_tool(f"{name}_tool")]

        with (
            patch.object(mcp_client, "settings", _settings()),
            patch.object(mcp_client, "cfg", cfg),
            patch.object(mcp_client, "_load_one", side_effect=load_side_effect),
        ):
            tools = await mcp_client.load_mcp_tools()

        assert {t.name for t in tools} == {"a_tool", "b_tool"}


# ── Missing-secret handling ──────────────────────────────────────────────────


class TestMissingSecret:
    async def test_server_needing_missing_secret_is_skipped(self):
        cfg = {
            "mcp": {
                "enabled": True,
                "servers": [
                    {
                        "name": "tavily",
                        "enabled": True,
                        "transport": "http",
                        "url": "https://mcp.tavily.com/mcp/",
                        "secret": "TAVILY_API_KEY",
                        "secret_query": "tavilyApiKey",
                    }
                ],
            }
        }
        load = AsyncMock()
        with (
            patch.object(mcp_client, "settings", _settings(tavily_api_key=None)),
            patch.object(mcp_client, "cfg", cfg),
            patch.object(mcp_client, "_load_one", load),
        ):
            tools = await mcp_client.load_mcp_tools()

        assert tools == []
        load.assert_not_called()  # skipped before ever connecting


# ── Connection building & secret injection ───────────────────────────────────


class TestBuildConnection:
    def test_stdio_without_secret(self):
        with patch.object(mcp_client, "settings", _settings()):
            conn = mcp_client._build_connection(
                {"name": "fetch", "transport": "stdio", "command": "uvx", "args": ["mcp-server-fetch"]}
            )
        assert conn == {"command": "uvx", "args": ["mcp-server-fetch"], "transport": "stdio"}

    def test_stdio_injects_secret_as_env(self):
        with patch.object(mcp_client, "settings", _settings(database_uri="postgresql://x")):
            conn = mcp_client._build_connection(
                {
                    "name": "postgres",
                    "transport": "stdio",
                    "command": "postgres-mcp",
                    "args": ["--access-mode=restricted"],
                    "secret": "DATABASE_URI",
                }
            )
        assert conn["env"] == {"DATABASE_URI": "postgresql://x"}

    def test_http_secret_appended_as_query_param(self):
        with patch.object(mcp_client, "settings", _settings(tavily_api_key="tvly-abc")):
            conn = mcp_client._build_connection(
                {
                    "name": "tavily",
                    "transport": "http",
                    "url": "https://mcp.tavily.com/mcp/",
                    "secret": "TAVILY_API_KEY",
                    "secret_query": "tavilyApiKey",
                }
            )
        assert conn["url"] == "https://mcp.tavily.com/mcp/?tavilyApiKey=tvly-abc"
        assert conn["transport"] == "http"

    def test_http_secret_without_query_uses_bearer_header(self):
        with patch.object(mcp_client, "settings", _settings(brave_api_key="brave-key")):
            conn = mcp_client._build_connection(
                {
                    "name": "brave",
                    "transport": "http",
                    "url": "https://example.com/mcp",
                    "secret": "BRAVE_API_KEY",
                }
            )
        assert conn["headers"] == {"Authorization": "Bearer brave-key"}

    def test_missing_secret_returns_none(self):
        with patch.object(mcp_client, "settings", _settings(tavily_api_key=None)):
            conn = mcp_client._build_connection(
                {
                    "name": "tavily",
                    "transport": "http",
                    "url": "https://mcp.tavily.com/mcp/",
                    "secret": "TAVILY_API_KEY",
                }
            )
        assert conn is None
