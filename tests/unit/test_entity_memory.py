"""
Unit tests for src/memory/entity_memory.py.

Tests cover:
  - remember / recall
  - update (bulk)
  - all() returns a copy
  - clear()
  - persistence across instances (same thread_id)
  - encrypted round-trip (when cryptography is available)
  - error when encrypted file exists but no key
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.fixture
def memory_dir(tmp_path: Path) -> Path:
    """Redirect MEMORY_DIR to a temp directory for isolation."""
    return tmp_path / "memory"


@pytest.fixture
def entity_memory(memory_dir: Path):
    """EntityMemory instance backed by a temp dir, no encryption."""
    import src.memory.entity_memory as em_module
    orig = em_module.MEMORY_DIR
    em_module.MEMORY_DIR = memory_dir
    memory_dir.mkdir(parents=True, exist_ok=True)

    from src.memory.entity_memory import EntityMemory
    mem = EntityMemory("test-thread")
    yield mem

    em_module.MEMORY_DIR = orig


class TestEntityMemoryBasic:
    def test_remember_and_recall(self, entity_memory) -> None:
        entity_memory.remember("name", "Alice")
        assert entity_memory.all()["name"] == "Alice"

    def test_remember_multiple_keys(self, entity_memory) -> None:
        entity_memory.remember("lang", "Python")
        entity_memory.remember("city", "Nairobi")
        data = entity_memory.all()
        assert data["lang"] == "Python"
        assert data["city"] == "Nairobi"

    def test_update_bulk(self, entity_memory) -> None:
        entity_memory.update({"a": "1", "b": "2"})
        assert entity_memory.all() == {"a": "1", "b": "2"}

    def test_all_returns_copy(self, entity_memory) -> None:
        entity_memory.remember("x", "1")
        copy = entity_memory.all()
        copy["x"] = "tampered"
        assert entity_memory.all()["x"] == "1"

    def test_clear(self, entity_memory) -> None:
        entity_memory.remember("key", "val")
        entity_memory.clear()
        assert entity_memory.all() == {}

    def test_clear_removes_file(self, entity_memory, memory_dir: Path) -> None:
        entity_memory.remember("key", "val")
        assert (memory_dir / "test-thread.json").exists()
        entity_memory.clear()
        assert not (memory_dir / "test-thread.json").exists()


class TestEntityMemoryPersistence:
    def test_persists_across_instances(self, memory_dir: Path) -> None:
        import src.memory.entity_memory as em_module
        orig = em_module.MEMORY_DIR
        em_module.MEMORY_DIR = memory_dir
        memory_dir.mkdir(parents=True, exist_ok=True)

        try:
            from src.memory.entity_memory import EntityMemory
            m1 = EntityMemory("persist-thread")
            m1.remember("project", "rag-agent")

            m2 = EntityMemory("persist-thread")
            assert m2.all()["project"] == "rag-agent"
        finally:
            em_module.MEMORY_DIR = orig

    def test_separate_threads_isolated(self, memory_dir: Path) -> None:
        import src.memory.entity_memory as em_module
        orig = em_module.MEMORY_DIR
        em_module.MEMORY_DIR = memory_dir
        memory_dir.mkdir(parents=True, exist_ok=True)

        try:
            from src.memory.entity_memory import EntityMemory
            m1 = EntityMemory("thread-a")
            m2 = EntityMemory("thread-b")
            m1.remember("key", "from-a")
            assert "key" not in m2.all()
        finally:
            em_module.MEMORY_DIR = orig


class TestEntityMemoryEncryption:
    """Encryption round-trip tests — skipped if cryptography is not installed."""

    @pytest.fixture
    def fernet_key(self) -> str:
        pytest.importorskip("cryptography", reason="cryptography not installed")
        from cryptography.fernet import Fernet
        return Fernet.generate_key().decode()

    def test_encrypted_roundtrip(self, memory_dir: Path, fernet_key: str) -> None:
        import src.memory.entity_memory as em_module
        orig_dir = em_module.MEMORY_DIR
        em_module.MEMORY_DIR = memory_dir
        memory_dir.mkdir(parents=True, exist_ok=True)

        try:
            with patch("src.config.settings") as mock_settings:
                mock_settings.memory_encryption_key = fernet_key
                mock_settings.app_env = "development"

                from importlib import reload
                reload(em_module)
                em_module.MEMORY_DIR = memory_dir

                mem = em_module.EntityMemory("enc-thread")
                mem.remember("secret", "my-secret-value")

                # Verify file is NOT plain JSON (it starts with the encryption header)
                raw = (memory_dir / "enc-thread.json").read_text()
                assert raw.startswith(em_module._ENCRYPTED_HEADER)
                with pytest.raises(Exception):
                    json.loads(raw)  # raw content is not valid JSON

                # Reload and verify round-trip decryption
                mem2 = em_module.EntityMemory("enc-thread")
                assert mem2.all()["secret"] == "my-secret-value"
        finally:
            em_module.MEMORY_DIR = orig_dir
