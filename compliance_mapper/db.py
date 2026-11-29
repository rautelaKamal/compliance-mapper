"""Talk to Postgres: open a connection, apply SQL migrations, format pgvector values.

Plain psycopg 3 and plain SQL. No ORM and no pgvector Python package: vectors are sent
as text literals like '[0.1,0.2,0.3]' and cast with ::vector inside the SQL.
"""

from pathlib import Path

import numpy as np
import psycopg
from psycopg.rows import TupleRow

from compliance_mapper.config import MIGRATIONS_DIR, database_url

Connection = psycopg.Connection[TupleRow]

CREATE_MIGRATIONS_TABLE = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    filename    text PRIMARY KEY,
    applied_at  timestamptz NOT NULL DEFAULT now()
)
"""

SELECT_APPLIED = "SELECT filename FROM schema_migrations"

INSERT_APPLIED = "INSERT INTO schema_migrations (filename) VALUES (%s)"


def connect(url: str | None = None) -> Connection:
    """Open an autocommit connection to the project database (config.database_url()).

    Autocommit means every statement commits on its own unless we wrap it in an explicit
    `with conn.transaction():` block. We do that for every multi-statement write, so a
    write is either fully done or not done at all, and there is never a hidden
    half-open transaction left behind by a read.
    """
    return psycopg.connect(url or database_url(), autocommit=True)


def migration_files(migrations_dir: Path = MIGRATIONS_DIR) -> list[Path]:
    """Return the migrations/*.sql files sorted by filename (001_..., 002_..., ...).

    The filename order is the apply order, so the numbering prefix is what decides it.
    """
    return sorted(migrations_dir.glob("*.sql"), key=lambda p: p.name)


def applied_migrations(conn: Connection) -> set[str]:
    """Return the filenames already recorded in schema_migrations."""
    return {row[0] for row in conn.execute(SELECT_APPLIED).fetchall()}


def apply_migrations(conn: Connection, migrations_dir: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply every migration not yet recorded, in filename order; return the new ones.

    Each file runs in its own transaction together with the row that records it, so a
    failing file leaves nothing behind and is retried next time. Files already in
    schema_migrations are skipped, which makes running this twice harmless.
    """
    conn.execute(CREATE_MIGRATIONS_TABLE)
    done = applied_migrations(conn)
    newly_applied: list[str] = []
    for path in migration_files(migrations_dir):
        if path.name in done:
            continue
        with conn.transaction():
            # bytes, not str: a whole SQL file is not a literal string in the code, and
            # psycopg runs a multi-statement file fine when no parameters are passed.
            conn.execute(path.read_bytes())
            conn.execute(INSERT_APPLIED, (path.name,))
        newly_applied.append(path.name)
    return newly_applied


def vector_literal(vector: np.ndarray) -> str:
    """Format a 1-D vector as pgvector's text form, e.g. '[0.5,-1,2.25e-05]'.

    '%.9g' keeps 9 significant digits, which is enough to give back exactly the same
    float32 value when pgvector parses it (pgvector stores float32). NaN and infinity
    are refused because pgvector rejects them anyway, and an early clear error is better.
    """
    if vector.ndim != 1:
        raise ValueError(f"expected a 1-D vector, got shape {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError("vector contains NaN or infinity")
    return "[" + ",".join(f"{float(x):.9g}" for x in vector) + "]"


def parse_vector_literal(text: str) -> np.ndarray:
    """Turn pgvector's text form '[0.5,-1,2]' back into a float32 numpy array.

    Used to read stored embeddings back (e.g. in tests that check what was written).
    """
    inner = text.strip()
    if not (inner.startswith("[") and inner.endswith("]")):
        raise ValueError(f"not a vector literal: {text[:40]!r}")
    body = inner[1:-1].strip()
    if not body:
        return np.zeros(0, dtype=np.float32)
    return np.array([float(x) for x in body.split(",")], dtype=np.float32)
