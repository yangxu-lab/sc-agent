"""Small file-backed cache for NCBI responses."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path


class FileCache:
    """Cache string values on disk with a TTL.

    Keys are hashed with SHA-256 so query text (including any unusual
    characters) never becomes a filesystem path.
    """

    def __init__(self, directory: str | Path, ttl_seconds: int = 7 * 24 * 3600):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds

    def _path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.directory / f"{digest}.json"

    def get(self, key: str) -> str | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        created_at = payload.get("created_at", 0)
        if self.ttl_seconds is not None and time.time() - created_at > self.ttl_seconds:
            return None
        value = payload.get("value")
        return value if isinstance(value, str) else None

    def set(self, key: str, value: str) -> None:
        payload = {"key": key, "created_at": time.time(), "value": value}
        path = self._path(key)
        path.write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
