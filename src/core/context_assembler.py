"""
Context assembler — builds and logs the full context sent to the LLM.
This is the core of context engineering: total visibility into what the model sees.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import structlog

from src.core.prompt_manager import load_prompt
from src.core.token_counter import count_tokens, log_token_budget

logger = structlog.get_logger()


@dataclass
class ContextBlock: #This class represents a block of context with a label, content, and token count.
    label: str
    content: str
    token_count: int = field(init=False)

    def __post_init__(self) -> None:
        self.token_count = count_tokens(self.content)


@dataclass
class AssembledContext: #Represents how an assembled class will look like,also includes the system prompt, 
    #retrieved documents, entity memory, conversation summary, and 
    # user message and calculates the total token count for the context.
    system_prompt: ContextBlock
    retrieved_docs: list[ContextBlock] = field(default_factory=list)
    entity_memory: ContextBlock | None = None
    conversation_summary: ContextBlock | None = None
    user_message: ContextBlock | None = None

    @property
    def total_tokens(self) -> int:
        blocks = [self.system_prompt, *self.retrieved_docs]
        if self.entity_memory:
            blocks.append(self.entity_memory)
        if self.conversation_summary:
            blocks.append(self.conversation_summary)
        if self.user_message:
            blocks.append(self.user_message)
        return sum(b.token_count for b in blocks)

    def log_breakdown(self) -> None:
        logger.info(   #Calculates and logs the token count breakdown for each section of the context,
            # including system prompt, retrieved documents, entity memory, conversation summary, user message, 
            # and total tokens.
            "context_breakdown",
            system=self.system_prompt.token_count,
            docs=sum(b.token_count for b in self.retrieved_docs),
            memory=self.entity_memory.token_count if self.entity_memory else 0,
            summary=self.conversation_summary.token_count if self.conversation_summary else 0,
            user=self.user_message.token_count if self.user_message else 0,
            total=self.total_tokens,
        )


class ContextAssembler:
    """
    Assembles a full context object for an LLM call.
    Tracks every token, every section.
    """

    def __init__(   #Intializes the ContextAssembler with a prompt name, prompt version, 
            #and token budget. The prompt name and version are used to load the appropriate system prompt,
            #  while the token budget is used to log warnings if the total context exceeds the specified limit.
        self,
        prompt_name: str = "main",
        prompt_version: str = "v1",
        token_budget: int = 8000,
    ) -> None:
        self.prompt_name = prompt_name
        self.prompt_version = prompt_version
        self.token_budget = token_budget

    def assemble(
        self,
        user_message: str,
        retrieved_docs: list[str] | None = None,
        entity_memory: dict | None = None,
        conversation_summary: str | None = None,
    ) -> AssembledContext:
        system_text = load_prompt(self.prompt_name, self.prompt_version)

        if entity_memory:
            mem_block = (
                "\n\n<entity_memory>\n"
                + "\n".join(f"• {k}: {v}" for k, v in entity_memory.items())
                + "\n</entity_memory>"
            )
            system_text += mem_block

        if conversation_summary:
            system_text += (
                f"\n\n<conversation_summary>\n{conversation_summary}\n</conversation_summary>"
            )

        ctx = AssembledContext(
            system_prompt=ContextBlock("system", system_text),
            retrieved_docs=[
                ContextBlock(f"doc_{i}", d) for i, d in enumerate(retrieved_docs or [])
            ],
            entity_memory=ContextBlock("entity_memory", str(entity_memory))
            if entity_memory
            else None,
            conversation_summary=ContextBlock("summary", conversation_summary)
            if conversation_summary
            else None,
            user_message=ContextBlock("user", user_message),
        )

        ctx.log_breakdown()
        log_token_budget("total_context", ctx.total_tokens, self.token_budget)

        if ctx.total_tokens > self.token_budget:
            # Trim lowest-priority (last) retrieved docs until we fit in budget.
            trimmed = list(ctx.retrieved_docs)
            original_doc_count = len(trimmed)
            while trimmed and ctx.total_tokens > self.token_budget:
                trimmed.pop()
                ctx = AssembledContext(
                    system_prompt=ctx.system_prompt,
                    retrieved_docs=trimmed,
                    entity_memory=ctx.entity_memory,
                    conversation_summary=ctx.conversation_summary,
                    user_message=ctx.user_message,
                )
            logger.warning(
                "context_trimmed_to_budget",
                removed_docs=original_doc_count - len(trimmed),
                remaining_docs=len(trimmed),
                final_tokens=ctx.total_tokens,
                budget=self.token_budget,
            )

        return ctx

    def to_api_messages(self, ctx: AssembledContext) -> tuple[str, list[dict]]:
        """Return (system_prompt, messages_list) ready for any LLM API."""
        doc_block = ""
        if ctx.retrieved_docs:
            parts = [f"[{i + 1}] {b.content}" for i, b in enumerate(ctx.retrieved_docs)]
            doc_block = "\n\n<retrieved_context>\n" + "\n\n".join(parts) + "\n</retrieved_context>"

        user_content = (ctx.user_message.content if ctx.user_message else "") + doc_block
        return ctx.system_prompt.content, [{"role": "user", "content": user_content}]
