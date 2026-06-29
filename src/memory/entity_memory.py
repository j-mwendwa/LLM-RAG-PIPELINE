"""
Entity memory — durable key/value facts about the user or domain that persist
across turns and get injected into the system prompt by the ContextAssembler.

Storage: one JSON file per thread under data/memory/.
Encryption: if MEMORY_ENCRYPTION_KEY is set in .env, all files are encrypted
at rest using Fernet symmetric encryption (AES-128-CBC + HMAC-SHA256).

Generate a key:
    python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"

Swap the file-based store for Redis/Postgres in high-scale production.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import structlog

from src.core.exceptions import ConfigError

if TYPE_CHECKING:
    pass

logger = structlog.get_logger()
MEMORY_DIR = Path("data/memory")

# Prefix written at the start of every encrypted file so we can detect
# whether an existing file is encrypted without needing extra metadata.
_ENCRYPTED_HEADER = "ENCRYPTED_V1:"


def _get_fernet():  # noqa: ANN202
    """
    Return a Fernet instance from settings, or None if no key is configured.

    Importing lazily so the module stays importable even without the
    `cryptography` package installed (dev setups without encryption).
    """
    from src.config import settings  # local import to avoid circular dependency

    key = settings.memory_encryption_key
    if not key:
        if settings.app_env == "production":
            logger.warning(
                "entity_memory_unencrypted",
                hint="Set MEMORY_ENCRYPTION_KEY in .env for production",
            )
        return None

    try:
        from cryptography.fernet import Fernet  # noqa: PLC0415

        return Fernet(key.encode())
    except ImportError as exc:
        raise ConfigError(
            "MEMORY_ENCRYPTION_KEY is set but the 'cryptography' package is not installed. "
            "Run: pip install cryptography"
        ) from exc
    except Exception as exc:
        raise ConfigError(
            f"Invalid MEMORY_ENCRYPTION_KEY — must be a valid Fernet key: {exc}"
        ) from exc


class EntityMemory:
    """Per-thread durable key/value store with optional encryption at rest."""

    def __init__(self, thread_id: str) -> None:
        self.thread_id = thread_id
        MEMORY_DIR.mkdir(parents=True, exist_ok=True)
        self._path = MEMORY_DIR / f"{thread_id}.json"
        self._fernet = _get_fernet()
        self._store: dict[str, str] = self._load()

    # ── Persistence ──────────────────────────────────────────────────────────

    def _load(self) -> dict[str, str]:
        if not self._path.exists():
            return {}
        raw = self._path.read_text(encoding="utf-8")
        if raw.startswith(_ENCRYPTED_HEADER):
            if self._fernet is None:
                raise ConfigError(
                    f"Memory file '{self._path}' is encrypted but "
                    "MEMORY_ENCRYPTION_KEY is not set. Cannot decrypt."
                )
            try:
                from cryptography.fernet import InvalidToken

                token = raw[len(_ENCRYPTED_HEADER):]
                return json.loads(self._fernet.decrypt(token.encode()))
            except InvalidToken as exc:
                raise ConfigError(
                    "Failed to decrypt entity memory — invalid or rotated key."
                ) from exc
        return json.loads(raw)

    def _flush(self) -> None:
        payload = json.dumps(self._store, indent=2)
        if self._fernet:
            token = self._fernet.encrypt(payload.encode()).decode()
            self._path.write_text(_ENCRYPTED_HEADER + token, encoding="utf-8")
        else:
            self._path.write_text(payload, encoding="utf-8")

    # ── Public API ────────────────────────────────────────────────────────────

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
