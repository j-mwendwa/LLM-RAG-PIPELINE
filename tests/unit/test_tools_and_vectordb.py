"""
Unit tests for tools and vectordb modules.

Covers:
  - src/tools/registry.py
  - src/tools/knowledge_base.py
  - src/vectordb/factory.py
  - src/vectordb/chroma_store.py
  - src/vectordb/qdrant_store.py
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# 1. src/tools/registry.py
# ---------------------------------------------------------------------------


class TestToolsRegistry:
    """Verify that TOOLS and TOOLS_BY_NAME are populated correctly."""

    def test_tools_list_is_not_empty(self):
        from src.tools.registry import TOOLS

        assert isinstance(TOOLS, list)
        assert len(TOOLS) >= 1, "Registry should contain at least one tool"

    def test_tools_contains_knowledge_base_search(self):
        from src.tools.registry import TOOLS

        names = [t.name for t in TOOLS]
        assert "knowledge_base_search" in names

    def test_tools_by_name_matches_tools_list(self):
        from src.tools.registry import TOOLS, TOOLS_BY_NAME

        assert isinstance(TOOLS_BY_NAME, dict)
        assert len(TOOLS_BY_NAME) == len(TOOLS)
        for tool in TOOLS:
            assert tool.name in TOOLS_BY_NAME
            assert TOOLS_BY_NAME[tool.name] is tool

    def test_tools_by_name_contains_knowledge_base_search(self):
        from src.tools.registry import TOOLS_BY_NAME

        assert "knowledge_base_search" in TOOLS_BY_NAME
        assert TOOLS_BY_NAME["knowledge_base_search"].name == "knowledge_base_search"


class TestRegistryMcpMerge:
    """Verify MCP tools merge into the live tool set without dropping base tools."""

    def teardown_method(self):
        # Reset registered MCP tools so tests stay isolated.
        from src.tools import registry

        registry.register_mcp_tools([])

    def test_register_mcp_tools_merges_with_base(self):
        from src.tools import registry

        mcp_tool = MagicMock()
        mcp_tool.name = "fetch_fetch"
        registry.register_mcp_tools([mcp_tool])

        names = {t.name for t in registry.get_tools()}
        assert "knowledge_base_search" in names  # base tool preserved
        assert "fetch_fetch" in names            # MCP tool added

        by_name = registry.get_tools_by_name()
        assert by_name["fetch_fetch"] is mcp_tool

    def test_register_mcp_tools_replaces_previous_set(self):
        from src.tools import registry

        first = MagicMock()
        first.name = "old_tool"
        registry.register_mcp_tools([first])

        second = MagicMock()
        second.name = "new_tool"
        registry.register_mcp_tools([second])

        names = {t.name for t in registry.get_tools()}
        assert "new_tool" in names
        assert "old_tool" not in names           # previous MCP set cleared


# ---------------------------------------------------------------------------
# 2. src/tools/knowledge_base.py
# ---------------------------------------------------------------------------


def _make_source_node(content: str, metadata: dict | None = None):
    """Helper to build a mock source node."""
    node = MagicMock()
    node.node.get_content.return_value = content
    node.node.metadata = metadata or {}
    return node


class TestScrubMetadata:
    """Test the private _scrub_metadata helper."""

    def test_keeps_safe_keys(self):
        from src.tools.knowledge_base import _scrub_metadata

        raw = {
            "file_name": "doc.pdf",
            "page_label": "3",
            "document_title": "My Doc",
            "internal_id": "abc123",
            "file_path": "/secret/path",
        }
        result = _scrub_metadata(raw)
        assert result == {
            "file_name": "doc.pdf",
            "page_label": "3",
            "document_title": "My Doc",
        }

    def test_strips_all_unsafe_keys(self):
        from src.tools.knowledge_base import _scrub_metadata

        raw = {"node_id": "x", "vector_store": "y"}
        assert _scrub_metadata(raw) == {}

    def test_empty_metadata(self):
        from src.tools.knowledge_base import _scrub_metadata

        assert _scrub_metadata({}) == {}


class TestKbSearch:
    """Test kb_search with mocked query engine."""

    @patch("src.tools.knowledge_base._query_engine")
    def test_successful_search_returns_formatted_results(self, mock_qe):
        from src.tools.knowledge_base import kb_search

        # Build a fake response with source nodes
        mock_response = MagicMock()
        mock_response.__str__ = lambda self: "Synthesized answer"
        mock_response.source_nodes = [
            _make_source_node("chunk 1 text", {"file_name": "a.pdf", "page_label": "1"}),
            _make_source_node("chunk 2 text", {"document_title": "Guide"}),
        ]
        mock_qe.return_value.query.return_value = mock_response

        result = kb_search("What is RAG?")

        assert result["answer"] == "Synthesized answer"
        assert result["contexts"] == ["chunk 1 text", "chunk 2 text"]
        assert result["sources"] == ["a.pdf", "Guide"]
        mock_qe.return_value.query.assert_called_once_with("What is RAG?")

    @patch("src.tools.knowledge_base._query_engine")
    def test_empty_results(self, mock_qe):
        from src.tools.knowledge_base import kb_search

        mock_response = MagicMock()
        mock_response.__str__ = lambda self: "No results found"
        mock_response.source_nodes = []
        mock_qe.return_value.query.return_value = mock_response

        result = kb_search("something obscure")

        assert result["answer"] == "No results found"
        assert result["contexts"] == []
        assert result["sources"] == []

    @patch("src.tools.knowledge_base._query_engine")
    def test_error_raises_retrieval_error(self, mock_qe):
        from src.core.exceptions import RetrievalError
        from src.tools.knowledge_base import kb_search

        mock_qe.return_value.query.side_effect = RuntimeError("connection lost")

        with pytest.raises(RetrievalError, match="Knowledge-base query failed"):
            kb_search("failing query")

    @patch("src.tools.knowledge_base._query_engine")
    def test_source_falls_back_to_unknown_source(self, mock_qe):
        """When no safe metadata key is present, 'unknown source' is used."""
        from src.tools.knowledge_base import kb_search

        mock_response = MagicMock()
        mock_response.__str__ = lambda self: "answer"
        mock_response.source_nodes = [
            _make_source_node("content", {"internal_id": "xyz"}),
        ]
        mock_qe.return_value.query.return_value = mock_response

        result = kb_search("q")
        assert result["sources"] == ["unknown source"]

    @patch("src.tools.knowledge_base._query_engine")
    def test_source_prefers_file_name_over_title(self, mock_qe):
        from src.tools.knowledge_base import kb_search

        mock_response = MagicMock()
        mock_response.__str__ = lambda self: "answer"
        mock_response.source_nodes = [
            _make_source_node("c", {"file_name": "report.pdf", "document_title": "Report"}),
        ]
        mock_qe.return_value.query.return_value = mock_response

        result = kb_search("q")
        assert result["sources"] == ["report.pdf"]

    @patch("src.tools.knowledge_base._query_engine")
    def test_response_without_source_nodes_attr(self, mock_qe):
        """If response has no source_nodes attribute, treat as empty."""
        from src.tools.knowledge_base import kb_search

        class BareResponse:
            def __str__(self):
                return "plain answer"

        mock_qe.return_value.query.return_value = BareResponse()

        result = kb_search("q")
        assert result["answer"] == "plain answer"
        assert result["contexts"] == []
        assert result["sources"] == []


class TestKnowledgeBaseSearchTool:
    """Test the @tool-decorated knowledge_base_search function."""

    @patch("src.tools.knowledge_base._query_engine")
    def test_tool_returns_answer_string(self, mock_qe):
        from src.tools.knowledge_base import knowledge_base_search

        mock_response = MagicMock()
        mock_response.__str__ = lambda self: "Tool answer"
        mock_response.source_nodes = []
        mock_qe.return_value.query.return_value = mock_response

        result = knowledge_base_search.invoke("test question")
        assert result == "Tool answer"


# ---------------------------------------------------------------------------
# 3. src/vectordb/factory.py
# ---------------------------------------------------------------------------


class TestVectorStoreFactory:
    """Test get_vector_store dispatches to the right backend."""

    @patch("src.vectordb.factory.settings")
    @patch("src.vectordb.factory.cfg", {"embeddings": {"dim": 384}})
    def test_chroma_backend(self, mock_settings):
        mock_settings.vector_backend = "chroma"
        mock_settings.chroma_collection = "test_collection"

        mock_chroma_collection = MagicMock()
        mock_chroma_vector_store = MagicMock()

        with (
            patch(
                "src.vectordb.chroma_store.get_or_create_collection",
                return_value=mock_chroma_collection,
            ) as mock_get_col,
            patch(
                "llama_index.vector_stores.chroma.ChromaVectorStore",
                return_value=mock_chroma_vector_store,
            ) as mock_cvs_cls,
        ):
            from src.vectordb.factory import get_vector_store

            result = get_vector_store()

        mock_get_col.assert_called_once_with("test_collection")
        mock_cvs_cls.assert_called_once_with(chroma_collection=mock_chroma_collection)
        assert result is mock_chroma_vector_store

    @patch("src.vectordb.factory.settings")
    @patch("src.vectordb.factory.cfg", {"embeddings": {"dim": 768}})
    def test_qdrant_backend(self, mock_settings):
        mock_settings.vector_backend = "qdrant"
        mock_settings.chroma_collection = "default_col"

        mock_client = MagicMock()
        mock_qdrant_store = MagicMock()

        with (
            patch(
                "src.vectordb.qdrant_store.get_qdrant_client",
                return_value=mock_client,
            ) as mock_get_client,
            patch(
                "src.vectordb.qdrant_store.ensure_collection",
            ) as mock_ensure,
            patch(
                "llama_index.vector_stores.qdrant.QdrantVectorStore",
                return_value=mock_qdrant_store,
            ) as mock_qvs_cls,
        ):
            from src.vectordb.factory import get_vector_store

            result = get_vector_store("my_collection")

        mock_get_client.assert_called_once()
        mock_ensure.assert_called_once_with(mock_client, "my_collection", vector_size=768)
        mock_qvs_cls.assert_called_once_with(
            client=mock_client, collection_name="my_collection", enable_hybrid=True
        )
        assert result is mock_qdrant_store

    @patch("src.vectordb.factory.settings")
    @patch("src.vectordb.factory.cfg", {})
    def test_invalid_backend_raises_config_error(self, mock_settings):
        from src.core.exceptions import ConfigError
        from src.vectordb.factory import get_vector_store

        mock_settings.vector_backend = "pinecone"
        mock_settings.chroma_collection = "col"

        with pytest.raises(ConfigError, match="Unknown VECTOR_BACKEND 'pinecone'"):
            get_vector_store()

    @patch("src.vectordb.factory.settings")
    @patch("src.vectordb.factory.cfg", {})
    def test_backend_is_case_insensitive(self, mock_settings):
        """Backend name is lowercased, so 'CHROMA' should work."""
        mock_settings.vector_backend = "CHROMA"
        mock_settings.chroma_collection = "test_col"

        mock_chroma_collection = MagicMock()
        mock_chroma_vector_store = MagicMock()

        with (
            patch(
                "src.vectordb.chroma_store.get_or_create_collection",
                return_value=mock_chroma_collection,
            ),
            patch(
                "llama_index.vector_stores.chroma.ChromaVectorStore",
                return_value=mock_chroma_vector_store,
            ),
        ):
            from src.vectordb.factory import get_vector_store

            result = get_vector_store()

        assert result is mock_chroma_vector_store

    @patch("src.vectordb.factory.settings")
    @patch("src.vectordb.factory.cfg", {})
    def test_default_dim_when_embeddings_config_missing(self, mock_settings):
        """When cfg has no 'embeddings' key, dim defaults to 384."""
        mock_settings.vector_backend = "qdrant"
        mock_settings.chroma_collection = "col"

        mock_client = MagicMock()
        mock_qdrant_store = MagicMock()

        with (
            patch(
                "src.vectordb.qdrant_store.get_qdrant_client",
                return_value=mock_client,
            ),
            patch(
                "src.vectordb.qdrant_store.ensure_collection",
            ) as mock_ensure,
            patch(
                "llama_index.vector_stores.qdrant.QdrantVectorStore",
                return_value=mock_qdrant_store,
            ),
        ):
            from src.vectordb.factory import get_vector_store

            get_vector_store()

        # dim should default to 384
        mock_ensure.assert_called_once_with(mock_client, "col", vector_size=384)


# ---------------------------------------------------------------------------
# 4. src/vectordb/chroma_store.py
# ---------------------------------------------------------------------------


class TestChromaStore:
    """Test chroma_store functions with mocked chromadb."""

    @patch("src.vectordb.chroma_store.settings")
    @patch("src.vectordb.chroma_store.chromadb")
    def test_get_chroma_client(self, mock_chromadb, mock_settings):
        mock_settings.chroma_host = "myhost"
        mock_settings.chroma_port = 9999
        mock_http_client = MagicMock()
        mock_chromadb.HttpClient.return_value = mock_http_client

        from src.vectordb.chroma_store import get_chroma_client

        client = get_chroma_client()

        mock_chromadb.HttpClient.assert_called_once()
        call_kwargs = mock_chromadb.HttpClient.call_args
        assert call_kwargs.kwargs["host"] == "myhost"
        assert call_kwargs.kwargs["port"] == 9999
        assert client is mock_http_client

    @patch("src.vectordb.chroma_store.settings")
    @patch("src.vectordb.chroma_store.chromadb")
    def test_get_or_create_collection_with_name(self, mock_chromadb, mock_settings):
        mock_settings.chroma_host = "localhost"
        mock_settings.chroma_port = 8001
        mock_settings.chroma_collection = "default_col"

        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_collection.count.return_value = 42
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_chromadb.HttpClient.return_value = mock_client

        from src.vectordb.chroma_store import get_or_create_collection

        result = get_or_create_collection("custom_col")

        mock_client.get_or_create_collection.assert_called_once_with(
            name="custom_col",
            metadata={"hnsw:space": "cosine"},
        )
        assert result is mock_collection

    @patch("src.vectordb.chroma_store.settings")
    @patch("src.vectordb.chroma_store.chromadb")
    def test_get_or_create_collection_default_name(self, mock_chromadb, mock_settings):
        mock_settings.chroma_host = "localhost"
        mock_settings.chroma_port = 8001
        mock_settings.chroma_collection = "my_default"

        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_chromadb.HttpClient.return_value = mock_client

        from src.vectordb.chroma_store import get_or_create_collection

        result = get_or_create_collection(None)

        mock_client.get_or_create_collection.assert_called_once_with(
            name="my_default",
            metadata={"hnsw:space": "cosine"},
        )
        assert result is mock_collection


# ---------------------------------------------------------------------------
# 5. src/vectordb/qdrant_store.py
# ---------------------------------------------------------------------------


class TestQdrantStore:
    """Test qdrant_store functions with mocked qdrant_client."""

    @patch("src.vectordb.qdrant_store.settings")
    @patch("src.vectordb.qdrant_store.QdrantClient")
    def test_get_qdrant_client(self, mock_qdrant_cls, mock_settings):
        mock_settings.qdrant_url = "http://qdrant:6333"
        mock_settings.qdrant_api_key = "secret-key"

        mock_client_instance = MagicMock()
        mock_qdrant_cls.return_value = mock_client_instance

        from src.vectordb.qdrant_store import get_qdrant_client

        client = get_qdrant_client()

        mock_qdrant_cls.assert_called_once_with(
            url="http://qdrant:6333", api_key="secret-key"
        )
        assert client is mock_client_instance

    @patch("src.vectordb.qdrant_store.settings")
    @patch("src.vectordb.qdrant_store.QdrantClient")
    def test_get_qdrant_client_no_api_key(self, mock_qdrant_cls, mock_settings):
        mock_settings.qdrant_url = "http://qdrant:6333"
        mock_settings.qdrant_api_key = None

        from src.vectordb.qdrant_store import get_qdrant_client

        get_qdrant_client()

        mock_qdrant_cls.assert_called_once_with(
            url="http://qdrant:6333", api_key=None
        )

    def test_ensure_collection_exists_already(self):
        from src.vectordb.qdrant_store import ensure_collection

        mock_client = MagicMock()
        mock_client.collection_exists.return_value = True

        ensure_collection(mock_client, "existing_col", vector_size=512)

        mock_client.collection_exists.assert_called_once_with("existing_col")
        mock_client.create_collection.assert_not_called()

    def test_ensure_collection_creates_new(self):
        from src.vectordb.qdrant_store import ensure_collection

        mock_client = MagicMock()
        mock_client.collection_exists.return_value = False

        ensure_collection(mock_client, "new_col", vector_size=768)

        mock_client.collection_exists.assert_called_once_with("new_col")
        mock_client.create_collection.assert_called_once()
        call_kwargs = mock_client.create_collection.call_args.kwargs
        assert call_kwargs["collection_name"] == "new_col"
        assert "dense" in call_kwargs["vectors_config"]
        assert "sparse" in call_kwargs["sparse_vectors_config"]

    def test_ensure_collection_default_vector_size(self):
        from src.vectordb.qdrant_store import ensure_collection

        mock_client = MagicMock()
        mock_client.collection_exists.return_value = False

        ensure_collection(mock_client, "col")

        call_kwargs = mock_client.create_collection.call_args.kwargs
        dense_params = call_kwargs["vectors_config"]["dense"]
        assert dense_params.size == 384
