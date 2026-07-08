"""
LangGraph node functions.
Each node: receives state → does work → returns a partial state update.
Never mutate state in place — always return a dict of changes.
"""

from __future__ import annotations

import json

import structlog
from langchain_core.language_models import LanguageModelLike
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import cfg, settings
from src.core.context_assembler import ContextAssembler
from src.core.token_counter import count_messages_tokens, log_token_budget
from src.graph.state import AgentState
from src.tools import registry

logger = structlog.get_logger()

# The LLM is bound to the tool set lazily (on first use) rather than at import,
# so tools loaded from MCP servers at startup are included in the binding.
_bound_llm_cache: LanguageModelLike | None = None
_bound_tool_count: int = -1


def _bound_llm() -> LanguageModelLike:
    """Return the Gemini model bound to the live tool set, rebinding if it grew."""
    global _bound_llm_cache, _bound_tool_count
    tools = registry.get_tools()
    if _bound_llm_cache is None or _bound_tool_count != len(tools):
        _bound_llm_cache = ChatGoogleGenerativeAI(
            model=cfg.get("llm", {}).get("default_model", "gemini-2.5-flash"),
            google_api_key=settings.google_api_key,
            max_tokens=cfg.get("llm", {}).get("max_tokens", 2048),
            temperature=cfg.get("llm", {}).get("temperature", 0.0),
        ).bind_tools(tools)
        _bound_tool_count = len(tools)
    return _bound_llm_cache


_assembler = ContextAssembler(
    prompt_name="main",
    prompt_version=cfg.get("prompts", {}).get("version", "v1"),
    token_budget=cfg.get("context", {}).get("target_context_tokens", 8000),
)


def content_to_text(content: object) -> str:
    """
    Flatten a LangChain message ``content`` into plain text.

    Gemini (via ``langchain-google-genai``) may return ``content`` as a list of
    content-part dicts (e.g. ``[{"type": "text", "text": "..."}]``) rather than a
    plain string. Naively ``str()``-ing that yields an ugly Python repr, so we
    concatenate the text parts and drop non-text parts (thoughts, signatures).
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: list[str] = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                out.append(str(part.get("text", "")))
        return "".join(out)
    return str(content)


async def agent_node(state: AgentState) -> dict:
    """Reason about the task; either call a tool or produce the final answer."""
    logger.info("agent_node", task=state["task"][:80], iteration=state.get("iteration", 0))

    # Assemble the system prompt with memory + summary for full context visibility.
    ctx = _assembler.assemble(
        user_message=state["task"],
        entity_memory=state.get("entity_memory") or None,
        conversation_summary=state.get("conversation_summary"),
    )

    messages = [SystemMessage(content=ctx.system_prompt.content), *state["messages"]]
    log_token_budget(
        "agent_context", count_messages_tokens([{"content": m.content} for m in messages])
    )

    response = await _bound_llm().ainvoke(messages)
    update: dict = {"messages": [response], "iteration": state.get("iteration", 0) + 1}

    if not response.tool_calls:
        update["final_answer"] = content_to_text(response.content)
    return update


async def tool_node(state: AgentState) -> dict:
    """Execute every tool call requested in the last AI message."""
    last = state["messages"][-1]
    assert isinstance(last, AIMessage)

    tools_by_name = registry.get_tools_by_name()
    tool_messages: list[ToolMessage] = []
    sources = list(state.get("sources", []))

    for call in last.tool_calls:
        tool = tools_by_name.get(call["name"])
        logger.info("tool_call", name=call["name"], args=call["args"])
        if tool is None:
            result = f"Unknown tool: {call['name']}"
        else:
            # ainvoke works for both the sync KB tool and async MCP tools.
            result = await tool.ainvoke(call["args"])
            if call["name"] == "knowledge_base_search":
                sources.append(str(call["args"].get("question", "")))
        tool_messages.append(
            ToolMessage(
                content=result if isinstance(result, str) else json.dumps(result),
                tool_call_id=call["id"],
            )
        )

    return {"messages": tool_messages, "sources": sources}


def rejection_node(state: AgentState) -> dict:
    """Executes only if the input guardrail fails."""
    security = state.get("input_security") or {}
    reason = security.get("reason", "Security violation.")
    response = AIMessage(content=f"Sorry, I cannot process this request. Safety Flag: {reason}")
    return {"messages": [response], "final_answer": response.content}
