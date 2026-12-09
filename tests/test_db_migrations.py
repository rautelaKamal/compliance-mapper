"""Migrations: applied in order, recorded, idempotent, and atomic per file."""

import shutil
from pathlib import Path

import pytest

from compliance_mapper.config import MIGRATIONS_DIR
from compliance_mapper.db import apply_migrations, connect

pytestmark = pytest.mark.db


def table_names(url: str) -> set[str]:
    """Return the names of the tables in the public schema."""
    with connect(url) as conn:
        rows = conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        return {row[0] for row in rows.fetchall()}


def test_migrations_create_schema_and_are_idempotent(empty_db_url: str) -> None:
    with connect(empty_db_url) as conn:
        assert apply_migrations(conn) == [
            "001_core.sql",
            "002_mappings.sql",
            "003_mapping_provenance.sql",
        ]
        assert apply_migrations(conn) == []
        recorded = conn.execute(
            "SELECT filename FROM schema_migrations ORDER BY filename"
        ).fetchall()
        assert recorded == [
            ("001_core.sql",),
            ("002_mappings.sql",),
            ("003_mapping_provenance.sql",),
        ]
        dims = conn.execute(
            "SELECT atttypmod FROM pg_attribute "
            "WHERE attrelid = 'topic_embeddings'::regclass AND attname = 'embedding'"
        ).fetchone()
        assert dims == (1024,)
        indexes = conn.execute(
            "SELECT indexname FROM pg_indexes WHERE schemaname = 'public'"
        ).fetchall()
        assert {
            "topic_embeddings_hnsw",
            "topic_embeddings_fts",
            "standard_sections_fts",
        } <= {row[0] for row in indexes}
    assert table_names(empty_db_url) == {
        "schema_migrations",
        "topics",
        "standard_sections",
        "section_topic_links",
        "topic_embeddings",
        "mappings",
    }


def test_failing_migration_leaves_nothing_behind(empty_db_url: str, tmp_path: Path) -> None:
    (tmp_path / "001_ok.sql").write_text("CREATE TABLE ok_table (x int);")
    (tmp_path / "002_bad.sql").write_text("CREATE TABLE half_done (x int);\nSELECT nonsense(;")
    with connect(empty_db_url) as conn:
        with pytest.raises(Exception, match="syntax error"):
            apply_migrations(conn, tmp_path)
        recorded = conn.execute("SELECT filename FROM schema_migrations").fetchall()
        assert recorded == [("001_ok.sql",)]
    assert table_names(empty_db_url) == {"schema_migrations", "ok_table"}


def test_migration_003_keeps_an_existing_pre_6b_row_null(empty_db_url: str, tmp_path: Path) -> None:
    """A database migrated before 2026-12-09 holds rows without the two fields: 003 still
    applies over them (its CHECKs accept NULL next to a missing field) and leaves them NULL."""
    for name in ("001_core.sql", "002_mappings.sql"):
        shutil.copy(MIGRATIONS_DIR / name, tmp_path / name)
    with connect(empty_db_url) as conn:
        assert apply_migrations(conn, tmp_path) == ["001_core.sql", "002_mappings.sql"]
        conn.execute(
            "INSERT INTO mappings (thread_id, query, proposal, status) "
            """VALUES ('t-old', 'q', '{"query": "q", "candidates": []}', 'pending')"""
        )
        conn.commit()
        assert apply_migrations(conn) == ["003_mapping_provenance.sql"]
        row = conn.execute("SELECT embedding_model, prompt_version FROM mappings").fetchone()
        assert row == (None, None)
