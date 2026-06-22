"""
Versioned prompt management.
Prompts live in prompts/ as .md files — never hardcoded in Python.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import structlog

from src.core.exceptions import PromptNotFoundError

logger = structlog.get_logger()
PROMPTS_DIR = Path("prompts")


@lru_cache(maxsize=64)
def load_prompt(name: str, version: str = "v1") -> str:
    """
    Load a prompt by name and version.

    Searches, in order:
      prompts/{name}_{version}.md
      prompts/system/{name}_{version}.md
      prompts/user/{name}_{version}.md
      prompts/few_shot/{name}_{version}.md
      prompts/{name}.md
    """
    candidates = [
        PROMPTS_DIR / f"{name}_{version}.md",
        PROMPTS_DIR / "system" / f"{name}_{version}.md",
        PROMPTS_DIR / "user" / f"{name}_{version}.md",
        PROMPTS_DIR / "few_shot" / f"{name}_{version}.md",
        PROMPTS_DIR / f"{name}.md",
    ]
    for path in candidates:
        if path.exists():
            content = path.read_text(encoding="utf-8").strip()
            logger.debug("prompt_loaded", name=name, version=version, path=str(path))
            return content
    raise PromptNotFoundError(
        f"Prompt '{name}' (version={version}) not found. "
        f"Searched: {[str(c) for c in candidates]}"
    )


def reload_prompts() -> None:
    """Clear cache to hot-reload prompts without restart."""
    load_prompt.cache_clear()
    logger.info("prompts_reloaded")
