"""
Central configuration — loads from .env and configs/config.yaml.
Import `settings` and `cfg` everywhere; never read os.environ directly.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog
import yaml
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = structlog.get_logger()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Providers
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None

    # Vector DBs
    vector_backend: str = "chroma"  # chroma | qdrant
    chroma_host: str = "localhost"
    chroma_port: int = 8001
    chroma_collection: str = "knowledge_base"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None

    # Observability
    langsmith_api_key: str | None = None
    langsmith_project: str | None = "rag-agent"
    langchain_tracing_v2: bool = False

    # API auth & rate limiting
    api_keys: str = "dev-local-key"
    rate_limit: str = "30/minute"

    # App
    app_env: str = "development"
    log_level: str = "INFO"
    app_port: int = 8000

    @property
    def allowed_api_keys(self) -> set[str]:
        """Parse the comma-separated API_KEYS env var into a set."""
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}

    @model_validator(mode="after")
    def check_at_least_one_llm(self) -> "Settings":
        if not any([self.anthropic_api_key, self.openai_api_key]):
            logger.warning("no_llm_api_key_set", hint="Set ANTHROPIC_API_KEY in .env")
        return self


def load_yaml_config(path: str = "configs/config.yaml") -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p) as f:
        return yaml.safe_load(f) or {}


# Singletons — import these everywhere
settings = Settings()
cfg = load_yaml_config()
