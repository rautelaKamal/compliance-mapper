"""Disk cache of LLM responses: one JSON file per (provider, model, prompt, schema).

Why: free-tier calls are limited per day, and a scored number must be reproducible. With
every response saved, a stopped run resumes where it stopped and a re-run of the same
settings makes no new calls (the same prompt always gives the same cached answer).
"""

import hashlib
import json
from pathlib import Path
from typing import Any


def cache_key(provider: str, model: str, prompt: str, schema_version: str) -> str:
    """sha256 of everything that decides the answer; any change gives a new key."""
    payload = json.dumps(
        {"provider": provider, "model": model, "prompt": prompt, "schema": schema_version},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def cache_path(cache_dir: Path, key: str) -> Path:
    """Where one response is stored."""
    return cache_dir / f"{key}.json"


def read_cached(path: Path) -> dict[str, Any] | None:
    """The saved response record, or None if this prompt was never answered."""
    if not path.exists():
        return None
    record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return record


def write_cached(path: Path, record: dict[str, Any]) -> None:
    """Save one response record (written to a temp file first, so it is never half-written)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
