"""
LangGraph node functions.
Each node: receives state → does work → returns a partial state update.
Never mutate state in place — always return a dict of changes.
"""
from __future__ import annotations

import json

import structlog
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import cfg, settings
from src.core.context_assembler import ContextAssembler
from src.core.token_counter import count_messages_tokens, log_token_budget
from src.graph.state import AgentState
from src.tools.registry import TOOLS, TOOLS_BY_NAME

logger = structlog.get_logger()

_llm = ChatGoogleGenerativeAI(
    model=cfg.get("llm", {}).get("default_model", "gemini-2.5-flash"),
    google_api_key=settings.google_api_key,
    max_tokens=cfg.get("llm", {}).get("max_tokens", 2048),
    temperature=cfg.get("llm", {}).get("temperature", 0.0),
).bind_tools(TOOLS)

_assembler = ContextAssembler(
    prompt_name="main",
    prompt_version=cfg.get("prompts", {}).get("version", "v1"),
    token_budget=cfg.get("context", {}).get("target_context_tokens", 8000),
)


def agent_node(state: AgentState) -> dict:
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

    response = _llm.invoke(messages)
    update: dict = {"messages": [response], "iteration": state.get("iteration", 0) + 1}

    if not response.tool_calls:
        update["final_answer"] = str(response.content)
    return update


def tool_node(state: AgentState) -> dict:
    """Execute every tool call requested in the last AI message."""
    last = state["messages"][-1]
    assert isinstance(last, AIMessage)

    tool_messages: list[ToolMessage] = []
    sources = list(state.get("sources", []))

    for call in last.tool_calls:
        tool = TOOLS_BY_NAME.get(call["name"])
        logger.info("tool_call", name=call["name"], args=call["args"])
        if tool is None:
            result = f"Unknown tool: {call['name']}"
        else:
            result = tool.invoke(call["args"])
            if call["name"] == "knowledge_base_search":
                sources.append(str(call["args"].get("question", "")))
        tool_messages.append(
            ToolMessage(
                content=result if isinstance(result, str) else json.dumps(result),
                tool_call_id=call["id"],
            )
        )

    return {"messages": tool_messages, "sources": sources}


def rejection_node(state: AgentState)-> dict:
    """Executes only if the input guardrail fails."""
    security = state.get("input_security") or {}
    reason = security.get("reason", "Security violation.")
    response = AIMessage(content=f"Sorry, I cannot process this request. Safety Flag: {reason}")
    return {"messages": [response], "final_answer": response.content}
