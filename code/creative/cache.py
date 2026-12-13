"""Persistent content-hashed cache for creative media inspection results."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

DEFAULT_CACHE_PATH = Path(__file__).resolve().parents[1] / "cache" / "media_cache.json"


def compute_file_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest for a local media file without modifying it."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def build_cache_key(
    ad_id: str,
    media_hashes: list[tuple[str, str]],
    segment_windows: list[tuple[int, int]] | None = None,
) -> str:
    """Build a deterministic cache key from ad_id, (media_path, sha256) pairs, and segments."""
    payload = {
        "ad_id": ad_id,
        "media": [[path, h] for path, h in media_hashes],
        "segments": [[s, e] for s, e in (segment_windows or [])],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class CreativeCache:
    """JSON file cache mapping content-hashed creative keys to Gemini inspection outputs."""

    def __init__(self, cache_path: Path | None = None) -> None:
        self.cache_path = cache_path or DEFAULT_CACHE_PATH
        self._data: dict[str, dict] = self._load()

    def _load(self) -> dict[str, dict]:
        if not self.cache_path.exists():
            return {}
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def get(self, key: str) -> dict | None:
        """Return cached creative inspection record if present."""
        entry = self._data.get(key)
        return dict(entry) if entry is not None else None

    def set(self, key: str, value: dict) -> None:
        """Store creative inspection record and flush atomically to disk."""
        self._data[key] = value
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(self.cache_path)

    def __len__(self) -> int:
        return len(self._data)
