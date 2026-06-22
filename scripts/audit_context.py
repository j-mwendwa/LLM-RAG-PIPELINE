"""
Print the full assembled context for a test message.
Use this to visually inspect what the model actually receives.

Usage: python scripts/audit_context.py --message "What is RAG?"
"""
from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from src.core.context_assembler import ContextAssembler

app = typer.Typer()
console = Console()


@app.command()
def audit(
    message: str = typer.Option("Tell me about context engineering", "--message", "-m"),
    prompt_version: str = typer.Option("v1", "--version", "-v"),
) -> None:
    assembler = ContextAssembler(prompt_version=prompt_version)
    ctx = assembler.assemble(
        user_message=message,
        retrieved_docs=["Sample retrieved document content goes here."],
        entity_memory={"user_name": "Alex", "preferred_language": "Python"},
    )
    system, messages = assembler.to_api_messages(ctx)

    console.print(
        Panel(
            Text(system, style="cyan"),
            title="[bold]SYSTEM PROMPT[/bold]",
            subtitle=f"{ctx.system_prompt.token_count} tokens",
        )
    )
    for m in messages:
        console.print(
            Panel(
                Text(m["content"][:2000], style="green"),
                title=f"[bold]{m['role'].upper()}[/bold]",
                subtitle=f"{ctx.total_tokens} total tokens",
            )
        )
    console.print(
        f"\n[bold]Token breakdown:[/bold] "
        f"system={ctx.system_prompt.token_count} | "
        f"docs={sum(b.token_count for b in ctx.retrieved_docs)} | "
        f"total={ctx.total_tokens}"
    )


if __name__ == "__main__":
    app()
