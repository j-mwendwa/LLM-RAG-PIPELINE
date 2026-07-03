"""
Tool registry — single place to resolve every tool the agent can call.

The base tool set (``knowledge_base_search``) is known at import time. Tools from
public MCP servers are loaded asynchronously at application startup and merged in
via :func:`register_mcp_tools`. Always resolve the live tool set through
:func:`get_tools` / :func:`get_tools_by_name` so late-registered MCP tools are
visible to both the LLM binding and the tool-executor node.
"""
from __future__ import annotations

from langchain_core.tools import BaseTool

from src.tools.knowledge_base import knowledge_base_search

# Tools always present, independent of MCP availability.
_BASE_TOOLS: list[BaseTool] = [
    knowledge_base_search,
]

# MCP-provided tools, populated once at startup (empty until then).
_mcp_tools: list[BaseTool] = []


def register_mcp_tools(tools: list[BaseTool]) -> None:
    """Replace the registered MCP tool set (called once at startup)."""
    global _mcp_tools
    _mcp_tools = list(tools)


def get_tools() -> list[BaseTool]:
    """Return the live tool set: base tools plus any registered MCP tools."""
    return [*_BASE_TOOLS, *_mcp_tools]


def get_tools_by_name() -> dict[str, BaseTool]:
    """Return the live name→tool map for dispatching tool calls."""
    return {t.name: t for t in get_tools()}


# Backward-compatible names — these reflect the base tool set at import time.
# Prefer the getters above so MCP tools registered at startup are included.
TOOLS: list[BaseTool] = _BASE_TOOLS
TOOLS_BY_NAME: dict[str, BaseTool] = {t.name: t for t in _BASE_TOOLS}
