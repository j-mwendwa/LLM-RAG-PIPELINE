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
    google_api_key: str | None = None      # primary — aistudio.google.com/apikey
    openai_api_key: str | None = None      # optional fallback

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

    # Memory encryption
    # Generate with: python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
    memory_encryption_key: str | None = None

    # CORS — comma-separated list of allowed origins.
    # Use "*" for open APIs, explicit origins for production.
    cors_origins: str = "http://localhost:3000,http://localhost:8000"

    # MCP — public MCP servers consumed as agent tools (see configs/config.yaml `mcp`).
    # Master on/off switch; per-server enablement + wiring lives in config.yaml.
    mcp_enabled: bool = True
    # Secrets for opt-in MCP servers (unset → that server is skipped with a warning).
    tavily_api_key: str | None = None       # Tavily hosted web-search MCP
    brave_api_key: str | None = None        # optional Brave Search MCP
    database_uri: str | None = None         # Postgres MCP Pro connection string

    @property
    def allowed_api_keys(self) -> set[str]:
        """Parse the comma-separated API_KEYS env var into a set."""
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}

    @model_validator(mode="after")
    def check_at_least_one_llm(self) -> Settings:
        if not any([self.google_api_key, self.openai_api_key]):
            logger.warning(
                "no_llm_api_key_set",
                hint="Set GOOGLE_API_KEY in .env (aistudio.google.com/apikey)",
            )
        return self

    @model_validator(mode="after")
    def check_production_api_keys(self) -> Settings:
        """Refuse to start in production if the insecure default key is still set."""
        _DEFAULT_KEY = "dev-local-key"  # noqa: N806
        if self.app_env == "production" and _DEFAULT_KEY in self.allowed_api_keys:
            raise ValueError(
                "Refusing to start in production mode with the default "
                f"'{_DEFAULT_KEY}' API key. "
                "Set a secure, unique API_KEYS value in your environment."
            )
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
