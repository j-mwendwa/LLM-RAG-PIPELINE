"""
Entity memory — durable key/value facts about the user or domain that persist
across turns and get injected into the system prompt by the ContextAssembler.

Backed by a simple JSON file per thread; swap for Redis/Postgres in production.
"""
from __future__ import annotations

import json
from pathlib import Path

import structlog

logger = structlog.get_logger()
MEMORY_DIR = Path("data/memory")


class EntityMemory:
    """Per-thread durable key/value store."""

    def __init__(self, thread_id: str) -> None:
        self.thread_id = thread_id
        MEMORY_DIR.mkdir(parents=True, exist_ok=True)
        self._path = MEMORY_DIR / f"{thread_id}.json"
        self._store: dict[str, str] = self._load()

    def _load(self) -> dict[str, str]:
        if self._path.exists():
            return json.loads(self._path.read_text())
        return {}

    def _flush(self) -> None:
        self._path.write_text(json.dumps(self._store, indent=2))

    def remember(self, key: str, value: str) -> None:
        self._store[key] = value
        self._flush()
        logger.info("entity_remembered", thread_id=self.thread_id, key=key)

    def update(self, facts: dict[str, str]) -> None:
        self._store.update(facts)
        self._flush()

    def all(self) -> dict[str, str]:
        return dict(self._store)

    def clear(self) -> None:
        self._store = {}
        if self._path.exists():
            self._path.unlink()
