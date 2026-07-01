"""
Unit tests for configuration, API schemas, auth, logging, and tracing modules.

Covers:
  - src/config.py          (Settings validators, allowed_api_keys, load_yaml_config)
  - src/api/schemas.py     (all Pydantic request/response models)
  - src/api/auth.py        (require_api_key dependency)
  - src/core/logging.py    (setup_logging)
  - src/core/tracing.py    (setup_langsmith)
"""
from __future__ import annotations

import os
import textwrap
from unittest.mock import patch

import pytest
from pydantic import ValidationError

# ---------------------------------------------------------------------------
# 1. src/config.py
# ---------------------------------------------------------------------------


class TestSettingsValidators:
    """Tests for Settings model validators and properties."""

    def _make_settings(self, **overrides):
        """Build a Settings instance with safe defaults (no .env side-effects)."""
        from src.config import Settings

        defaults = {
            "google_api_key": "test-google-key",
            "openai_api_key": None,
            "api_keys": "key-one,key-two",
            "app_env": "development",
        }
        defaults.update(overrides)
        # _env_file=None prevents reading a real .env file during tests
        return Settings(_env_file=None, **defaults)

    # -- check_at_least_one_llm -----------------------------------------------

    def test_warning_when_no_llm_keys_set(self):
        """Validator should log a warning when neither LLM key is provided."""
        with patch("src.config.logger") as mock_logger:
            s = self._make_settings(google_api_key=None, openai_api_key=None)
            mock_logger.warning.assert_called_once()
            args, kwargs = mock_logger.warning.call_args
            assert args[0] == "no_llm_api_key_set"
            assert s is not None  # still returns the instance

    def test_no_warning_when_google_key_set(self):
        """No warning when at least GOOGLE_API_KEY is present."""
        with patch("src.config.logger") as mock_logger:
            self._make_settings(google_api_key="gk", openai_api_key=None)
            mock_logger.warning.assert_not_called()

    def test_no_warning_when_openai_key_set(self):
        """No warning when at least OPENAI_API_KEY is present."""
        with patch("src.config.logger") as mock_logger:
            self._make_settings(google_api_key=None, openai_api_key="ok")
            mock_logger.warning.assert_not_called()

    def test_no_warning_when_both_keys_set(self):
        """No warning when both keys are present."""
        with patch("src.config.logger") as mock_logger:
            self._make_settings(google_api_key="gk", openai_api_key="ok")
            mock_logger.warning.assert_not_called()

    # -- check_production_api_keys --------------------------------------------

    def test_production_with_default_key_raises(self):
        """Production mode must not use the insecure default key."""
        with pytest.raises(ValidationError, match="Refusing to start in production"):
            self._make_settings(app_env="production", api_keys="dev-local-key")

    def test_production_with_default_key_among_others_raises(self):
        """Even if other keys exist, having 'dev-local-key' in production is rejected."""
        with pytest.raises(ValidationError, match="Refusing to start in production"):
            self._make_settings(
                app_env="production", api_keys="real-key,dev-local-key"
            )

    def test_production_with_secure_key_ok(self):
        """Production with a non-default key should pass."""
        s = self._make_settings(app_env="production", api_keys="super-secret-key")
        assert s.app_env == "production"

    def test_development_with_default_key_ok(self):
        """Development mode should happily accept the default key."""
        s = self._make_settings(app_env="development", api_keys="dev-local-key")
        assert "dev-local-key" in s.allowed_api_keys

    # -- allowed_api_keys property --------------------------------------------

    def test_allowed_api_keys_single(self):
        s = self._make_settings(api_keys="single-key")
        assert s.allowed_api_keys == {"single-key"}

    def test_allowed_api_keys_multiple(self):
        s = self._make_settings(api_keys="a,b,c")
        assert s.allowed_api_keys == {"a", "b", "c"}

    def test_allowed_api_keys_strips_whitespace(self):
        s = self._make_settings(api_keys=" a , b , c ")
        assert s.allowed_api_keys == {"a", "b", "c"}

    def test_allowed_api_keys_ignores_empty_segments(self):
        s = self._make_settings(api_keys="a,,b,  ,c")
        assert s.allowed_api_keys == {"a", "b", "c"}


class TestLoadYamlConfig:
    """Tests for the load_yaml_config helper."""

    def test_missing_file_returns_empty_dict(self, tmp_path):
        from src.config import load_yaml_config

        result = load_yaml_config(str(tmp_path / "nonexistent.yaml"))
        assert result == {}

    def test_valid_yaml_returns_dict(self, tmp_path):
        from src.config import load_yaml_config

        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(textwrap.dedent("""\
            retriever:
              top_k: 5
            llm:
              model: gemini-2.5-flash
        """))
        result = load_yaml_config(str(cfg_file))
        assert result["retriever"]["top_k"] == 5
        assert result["llm"]["model"] == "gemini-2.5-flash"

    def test_empty_yaml_returns_empty_dict(self, tmp_path):
        from src.config import load_yaml_config

        cfg_file = tmp_path / "empty.yaml"
        cfg_file.write_text("")
        result = load_yaml_config(str(cfg_file))
        assert result == {}

    def test_yaml_with_only_null_returns_empty_dict(self, tmp_path):
        from src.config import load_yaml_config

        cfg_file = tmp_path / "null.yaml"
        cfg_file.write_text("---\n")
        result = load_yaml_config(str(cfg_file))
        assert result == {}


# ---------------------------------------------------------------------------
# 2. src/api/schemas.py
# ---------------------------------------------------------------------------


class TestChatRequest:
    """Tests for the ChatRequest schema."""

    def test_valid_request(self):
        from src.api.schemas import ChatRequest

        req = ChatRequest(message="Hello, world!")
        assert req.message == "Hello, world!"
        assert req.thread_id is None

    def test_valid_request_with_thread_id(self):
        from src.api.schemas import ChatRequest

        req = ChatRequest(message="Hi", thread_id="tid-123")
        assert req.thread_id == "tid-123"

    def test_empty_message_rejected(self):
        from src.api.schemas import ChatRequest

        with pytest.raises(ValidationError) as exc_info:
            ChatRequest(message="")
        assert "message" in str(exc_info.value).lower()

    def test_missing_message_rejected(self):
        from src.api.schemas import ChatRequest

        with pytest.raises(ValidationError):
            ChatRequest()  # type: ignore[call-arg]

    def test_too_long_message_rejected(self):
        from src.api.schemas import ChatRequest

        with pytest.raises(ValidationError) as exc_info:
            ChatRequest(message="x" * 4_001)
        assert "message" in str(exc_info.value).lower()

    def test_max_length_message_accepted(self):
        from src.api.schemas import ChatRequest

        req = ChatRequest(message="x" * 4_000)
        assert len(req.message) == 4_000

    def test_min_length_message_accepted(self):
        from src.api.schemas import ChatRequest

        req = ChatRequest(message="a")
        assert req.message == "a"


class TestChatResponse:
    """Tests for the ChatResponse schema."""

    def test_valid_response(self):
        from src.api.schemas import ChatResponse

        resp = ChatResponse(answer="42", thread_id="t1")
        assert resp.answer == "42"
        assert resp.sources == []
        assert resp.thread_id == "t1"
        assert resp.guardrail_triggered is False

    def test_response_with_all_fields(self):
        from src.api.schemas import ChatResponse

        resp = ChatResponse(
            answer="result",
            sources=["s1", "s2"],
            thread_id="t2",
            guardrail_triggered=True,
        )
        assert resp.sources == ["s1", "s2"]
        assert resp.guardrail_triggered is True

    def test_missing_required_fields(self):
        from src.api.schemas import ChatResponse

        with pytest.raises(ValidationError):
            ChatResponse()  # type: ignore[call-arg]


class TestIngestSchemas:
    """Tests for IngestRequest and IngestResponse schemas."""

    def test_ingest_request_defaults(self):
        from src.api.schemas import IngestRequest

        req = IngestRequest()
        assert req.directory == "data/raw"
        assert req.collection is None

    def test_ingest_request_custom(self):
        from src.api.schemas import IngestRequest

        req = IngestRequest(directory="/data/custom", collection="my_col")
        assert req.directory == "/data/custom"
        assert req.collection == "my_col"

    def test_ingest_response(self):
        from src.api.schemas import IngestResponse

        resp = IngestResponse(status="ok")
        assert resp.status == "ok"
        assert resp.collection is None

    def test_ingest_response_with_collection(self):
        from src.api.schemas import IngestResponse

        resp = IngestResponse(status="ok", collection="col1")
        assert resp.collection == "col1"


class TestHealthResponse:
    def test_valid_construction(self):
        from src.api.schemas import HealthResponse

        h = HealthResponse(status="ok", env="development", vector_backend="chroma")
        assert h.status == "ok"
        assert h.env == "development"
        assert h.vector_backend == "chroma"

    def test_missing_fields(self):
        from src.api.schemas import HealthResponse

        with pytest.raises(ValidationError):
            HealthResponse(status="ok")  # type: ignore[call-arg]


class TestVersionResponse:
    def test_valid_construction(self):
        from src.api.schemas import VersionResponse

        v = VersionResponse(
            version="1.0.0",
            env="production",
            features={"hybrid_search": True},
        )
        assert v.version == "1.0.0"
        assert v.features == {"hybrid_search": True}

    def test_missing_fields(self):
        from src.api.schemas import VersionResponse

        with pytest.raises(ValidationError):
            VersionResponse(version="1.0.0")  # type: ignore[call-arg]


class TestThreadDeleteResponse:
    def test_valid_construction(self):
        from src.api.schemas import ThreadDeleteResponse

        r = ThreadDeleteResponse(thread_id="t-1", status="deleted")
        assert r.thread_id == "t-1"
        assert r.status == "deleted"

    def test_missing_fields(self):
        from src.api.schemas import ThreadDeleteResponse

        with pytest.raises(ValidationError):
            ThreadDeleteResponse(thread_id="t-1")  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# 3. src/api/auth.py
# ---------------------------------------------------------------------------


class TestRequireApiKey:
    """Tests for the require_api_key FastAPI dependency."""

    @pytest.mark.asyncio
    async def test_valid_key_passes(self):
        from src.api.auth import require_api_key

        with patch("src.api.auth.settings") as mock_settings:
            mock_settings.allowed_api_keys = {"valid-key-1", "valid-key-2"}
            result = await require_api_key(x_api_key="valid-key-1")
            assert result == "valid-key-1"

    @pytest.mark.asyncio
    async def test_invalid_key_raises_401(self):
        from fastapi import HTTPException

        from src.api.auth import require_api_key

        with patch("src.api.auth.settings") as mock_settings:
            mock_settings.allowed_api_keys = {"valid-key"}
            with pytest.raises(HTTPException) as exc_info:
                await require_api_key(x_api_key="wrong-key")
            assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_missing_key_raises_401(self):
        from fastapi import HTTPException

        from src.api.auth import require_api_key

        with patch("src.api.auth.settings") as mock_settings:
            mock_settings.allowed_api_keys = {"valid-key"}
            with pytest.raises(HTTPException) as exc_info:
                await require_api_key(x_api_key=None)
            assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_empty_string_key_raises_401(self):
        from fastapi import HTTPException

        from src.api.auth import require_api_key

        with patch("src.api.auth.settings") as mock_settings:
            mock_settings.allowed_api_keys = {"valid-key"}
            with pytest.raises(HTTPException) as exc_info:
                await require_api_key(x_api_key="")
            assert exc_info.value.status_code == 401


# ---------------------------------------------------------------------------
# 4. src/core/logging.py
# ---------------------------------------------------------------------------


class TestSetupLogging:
    """Tests for the setup_logging function."""

    @patch("src.core.logging.structlog")
    @patch("src.core.logging.settings")
    def test_setup_logging_development(self, mock_settings, mock_structlog):
        """In development, ConsoleRenderer should be selected."""
        from src.core.logging import setup_logging

        mock_settings.log_level = "DEBUG"
        mock_settings.app_env = "development"
        setup_logging()
        mock_structlog.configure.assert_called_once()

    @patch("src.core.logging.structlog")
    @patch("src.core.logging.settings")
    def test_setup_logging_production(self, mock_settings, mock_structlog):
        """In production, JSONRenderer should be selected."""
        from src.core.logging import setup_logging

        mock_settings.log_level = "WARNING"
        mock_settings.app_env = "production"
        setup_logging()
        mock_structlog.configure.assert_called_once()

    @patch("src.core.logging.structlog")
    @patch("src.core.logging.settings")
    def test_setup_logging_invalid_log_level_defaults_to_info(
        self, mock_settings, mock_structlog
    ):
        """An invalid log_level string should fall back to INFO."""
        from src.core.logging import setup_logging

        mock_settings.log_level = "NONEXISTENT"
        mock_settings.app_env = "development"
        setup_logging()
        # Verify configure was called (the getattr fallback to INFO is exercised)
        mock_structlog.configure.assert_called_once()


# ---------------------------------------------------------------------------
# 5. src/core/tracing.py
# ---------------------------------------------------------------------------


class TestSetupLangsmith:
    """Tests for the setup_langsmith function."""

    @patch("src.core.tracing.logger")
    @patch("src.core.tracing.settings")
    def test_disabled_when_no_api_key(self, mock_settings, mock_logger):
        """Should log info and return early when no LangSmith key is set."""
        from src.core.tracing import setup_langsmith

        mock_settings.langsmith_api_key = None
        setup_langsmith()
        mock_logger.info.assert_called_once_with(
            "langsmith_disabled", reason="no LANGSMITH_API_KEY"
        )

    @patch("src.core.tracing.logger")
    @patch("src.core.tracing.settings")
    def test_enabled_with_api_key_and_project(self, mock_settings, mock_logger):
        """Should set env vars and log when LangSmith key + project are provided."""
        from src.core.tracing import setup_langsmith

        mock_settings.langsmith_api_key = "ls-test-key"
        mock_settings.langsmith_project = "my-project"

        with patch.dict(os.environ, {}, clear=False):
            setup_langsmith()
            assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
            assert os.environ["LANGCHAIN_API_KEY"] == "ls-test-key"
            assert os.environ["LANGCHAIN_PROJECT"] == "my-project"
            mock_logger.info.assert_called_once_with(
                "langsmith_enabled", project="my-project"
            )

    @patch("src.core.tracing.logger")
    @patch("src.core.tracing.settings")
    def test_enabled_without_project(self, mock_settings, mock_logger):
        """When langsmith_project is None, LANGCHAIN_PROJECT should not be set."""
        from src.core.tracing import setup_langsmith

        mock_settings.langsmith_api_key = "ls-test-key"
        mock_settings.langsmith_project = None

        # Start with a clean env — remove LANGCHAIN_PROJECT if it exists
        env = os.environ.copy()
        env.pop("LANGCHAIN_PROJECT", None)
        with patch.dict(os.environ, env, clear=True):
            setup_langsmith()
            assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
            assert os.environ["LANGCHAIN_API_KEY"] == "ls-test-key"
            assert "LANGCHAIN_PROJECT" not in os.environ
            mock_logger.info.assert_called_once_with(
                "langsmith_enabled", project=None
            )
