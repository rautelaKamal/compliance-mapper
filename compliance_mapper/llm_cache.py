"""Disk cache of LLM responses: one JSON file per (provider, model, prompt, settings).

Why: free-tier calls are limited per day, and a scored number must be reproducible. With
every response saved, a stopped run resumes where it stopped and a re-run of the same
settings makes no new calls (the same prompt always gives the same cached answer).
"""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def sha256_text(text: str) -> str:
    """sha256 hex digest of a text (UTF-8)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_key(
    provider: str,
    model: str,
    template_sha: str,
    prompt: str,
    shown_ids: Sequence[str],
    settings: dict[str, Any],
) -> str:
    """sha256 of everything that decides the answer; any change gives a new key.

    - provider and model: a different model gives a different answer;
    - template_sha (verifier.prompt_template_sha): the fixed wording, prompt version and
      answer schema, so ANY prompt or schema edit forces new calls;
    - the sha256 of the full rendered prompt: covers the query and every candidate text;
    - shown_ids: the candidate topics in the order shown (letter A is the first), since
      the answer's letters are turned back into these ids;
    - settings: the answer-affecting call settings (temperature, K).
    """
    payload = json.dumps(
        {
            "provider": provider,
            "model": model,
            "prompt_template_sha256": template_sha,
            "prompt_sha256": sha256_text(prompt),
            "shown_ids": list(shown_ids),
            "settings": settings,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return sha256_text(payload)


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
