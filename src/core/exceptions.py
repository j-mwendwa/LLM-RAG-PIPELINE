"""Project-wide exception hierarchy."""
from __future__ import annotations


class RagAgentError(Exception):
    """Base class for all application errors."""


class ConfigError(RagAgentError):
    """Raised when configuration is missing or invalid."""


class PromptNotFoundError(RagAgentError):
    """Raised when a requested prompt file cannot be located."""


class IngestionError(RagAgentError):
    """Raised when document ingestion fails."""


class RetrievalError(RagAgentError):
    """Raised when retrieval from the knowledge base fails."""


class ToolError(RagAgentError):
    """Raised when an agent tool fails to execute."""


class AuthError(RagAgentError):
    """Raised on authentication / authorization failures."""


class GuardrailError(RagAgentError):
    """Raised when a guardrail rejects an input or output."""
