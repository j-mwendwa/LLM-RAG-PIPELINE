"""
Load tools from public MCP servers via ``langchain-mcp-adapters``.

Server wiring is declared in ``configs/config.yaml`` under ``mcp.servers``; secrets
are pulled from :data:`src.config.settings` (never hard-coded). Each enabled server
is loaded in isolation — one server failing (missing ``uvx``/``npx`` binary,
unreachable URL, missing secret) is logged and skipped without taking down the
others. This deliberately avoids ``MultiServerMCPClient``'s all-or-nothing
``get_tools()`` behaviour (langchain-mcp-adapters issue #492).
"""
from __future__ import annotations

from typing import Any

import structlog
from langchain_core.tools import BaseTool

from src.config import cfg, settings

logger = structlog.get_logger()


def _secret_value(secret_name: str) -> str | None:
    """Resolve an env-var NAME (e.g. ``TAVILY_API_KEY``) to its Settings value."""
    return getattr(settings, secret_name.lower(), None)


def _build_connection(server: dict[str, Any]) -> dict[str, Any] | None:
    """
    Translate one ``config.yaml`` server entry into a MultiServerMCPClient
    connection dict, injecting any required secret.

    Returns ``None`` (and logs) if a required secret is missing so the caller can
    skip the server cleanly.
    """
    name = server["name"]
    transport = server.get("transport", "stdio")
    secret_name = server.get("secret")
    secret = _secret_value(secret_name) if secret_name else None

    if secret_name and not secret:
        logger.warning(
            "mcp_server_skipped_missing_secret", server=name, secret=secret_name
        )
        return None

    if transport in ("http", "streamable_http", "sse"):
        url = server["url"]
        # Secret carried as a URL query param (e.g. Tavily's ?tavilyApiKey=).
        query_param = server.get("secret_query")
        if secret and query_param:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}{query_param}={secret}"
        conn: dict[str, Any] = {"url": url, "transport": transport}
        if secret and not query_param:
            # Fall back to a bearer header for HTTP servers without a query param.
            conn["headers"] = {"Authorization": f"Bearer {secret}"}
        return conn

    # stdio subprocess.
    conn = {
        "command": server["command"],
        "args": list(server.get("args", [])),
        "transport": "stdio",
    }
    # For stdio, a secret is exposed to the subprocess as an env var of its name.
    if secret and secret_name:
        conn["env"] = {secret_name: secret}
    return conn


async def _load_one(name: str, conn: dict[str, Any]) -> list[BaseTool]:
    """Load tools from a single MCP server, prefixing names to avoid collisions."""
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient({name: conn})
    tools = await client.get_tools()
    # Namespace tool names by server so two servers can't collide (e.g. two
    # ``search`` tools). Preserve everything else about the tool.
    for tool in tools:
        if not tool.name.startswith(f"{name}_"):
            tool.name = f"{name}_{tool.name}"
    return tools


async def load_mcp_tools() -> list[BaseTool]:
    """
    Load and aggregate tools from every enabled MCP server.

    Returns an empty list when MCP is disabled (``MCP_ENABLED=false`` or
    ``mcp.enabled: false``) or when no server is enabled. Failures are isolated
    per server so a healthy server's tools are never lost to a broken neighbour.
    """
    mcp_cfg = cfg.get("mcp", {})
    if not settings.mcp_enabled or not mcp_cfg.get("enabled", False):
        logger.info("mcp_disabled")
        return []

    servers = [s for s in mcp_cfg.get("servers", []) if s.get("enabled", False)]
    if not servers:
        logger.info("mcp_no_enabled_servers")
        return []

    all_tools: list[BaseTool] = []
    for server in servers:
        name = server["name"]
        conn = _build_connection(server)
        if conn is None:
            continue
        try:
            tools = await _load_one(name, conn)
        except Exception as exc:  # noqa: BLE001 — isolate per-server failures
            logger.warning(
                "mcp_server_load_failed",
                server=name,
                transport=server.get("transport", "stdio"),
                error=str(exc),
            )
            continue
        all_tools.extend(tools)
        logger.info(
            "mcp_server_loaded",
            server=name,
            transport=server.get("transport", "stdio"),
            tool_count=len(tools),
            tools=[t.name for t in tools],
        )

    logger.info("mcp_tools_loaded", total=len(all_tools))
    return all_tools
