"""Paths and settings shared by every script, so nobody hard-codes them twice."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = REPO_ROOT / "results"
DOCS_DIR = REPO_ROOT / "docs"
MIGRATIONS_DIR = REPO_ROOT / "migrations"

TOPICS_JSONL = PROCESSED_DIR / "topics.jsonl"
SECTIONS_JSONL = PROCESSED_DIR / "sections.jsonl"

DEFAULT_DATABASE_URL = "postgresql://mapper:mapper@localhost:5433/compliance_mapper"
DEFAULT_EMBED_MODEL = "BAAI/bge-m3"


def database_url() -> str:
    """Return the Postgres URL from the DATABASE_URL env var, or the docker-compose default.

    One function so tests, scripts and CI all agree on where the database is.
    """
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


def embed_model_name() -> str:
    """Return the embedding model id from EMBED_MODEL, defaulting to BAAI/bge-m3."""
    return os.environ.get("EMBED_MODEL", DEFAULT_EMBED_MODEL)


def embed_batch_size() -> int:
    """Return the embedding batch size from EMBED_BATCH_SIZE (default 16, small for 8 GB RAM)."""
    return int(os.environ.get("EMBED_BATCH_SIZE", "16"))


# Live service (week 3). No scored step found a confidence threshold whose auto-accept
# precision reaches the 0.70 target (steps 4, 5 and 6b: docs/ABLATION.md; TEST agrees,
# docs/TEST-RESULTS.md), so the live workflow auto-accepts nothing: every mapping goes to
# human review. Set a number here only after a scored DEV step chooses one.
LIVE_AUTO_ACCEPT_THRESHOLD: float | None = None
