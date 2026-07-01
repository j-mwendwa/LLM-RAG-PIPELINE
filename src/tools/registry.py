"""
Tool registry — single place to register every tool the agent can call.
Import TOOLS to bind them to an LLM, and TOOLS_BY_NAME to dispatch tool calls.
"""
from __future__ import annotations

from langchain_core.tools import BaseTool

from src.tools.knowledge_base import knowledge_base_search

TOOLS: list[BaseTool] = [
    knowledge_base_search,

]

TOOLS_BY_NAME: dict[str, BaseTool] = {t.name: t for t in TOOLS}
