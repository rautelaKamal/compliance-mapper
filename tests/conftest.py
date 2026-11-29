"""Database fixtures: every DB test gets its own throwaway database.

The server is the one at config.database_url() (docker-compose locally, a service in
CI). We never touch the project database itself: each test creates a uniquely named
database, applies the migrations, and drops it afterwards. If the server cannot be
reached, DB tests are skipped instead of failing.
"""

import uuid
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from compliance_mapper.config import database_url
from compliance_mapper.db import Connection, apply_migrations, connect
from compliance_mapper.loader import load_records
from compliance_mapper.records import Section, Topic, read_sections, read_topics

TINY = Path(__file__).parent / "fixtures" / "tiny"


@pytest.fixture(scope="session")
def server_url() -> str:
    """Return the server URL, or skip the test if no Postgres answers there."""
    url = database_url()
    try:
        with psycopg.connect(url, connect_timeout=3):
            pass
    except psycopg.OperationalError as exc:
        pytest.skip(f"Postgres not reachable at DATABASE_URL: {exc}")
    return url


@pytest.fixture
def empty_db_url(server_url: str) -> Iterator[str]:
    """Create an empty, uniquely named database; yield its URL; drop it afterwards."""
    name = f"cm_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(server_url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        yield make_conninfo(server_url, dbname=name)
    finally:
        with psycopg.connect(server_url, autocommit=True) as admin:
            admin.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
            )


@pytest.fixture
def db(empty_db_url: str) -> Iterator[Connection]:
    """Yield a connection to a fresh database with all migrations applied."""
    with connect(empty_db_url) as conn:
        apply_migrations(conn)
        yield conn


@pytest.fixture
def tiny_topics() -> list[Topic]:
    """The 5 topics of tests/fixtures/tiny."""
    return read_topics(TINY / "topics.jsonl")


@pytest.fixture
def tiny_sections() -> list[Section]:
    """The 9 sections (ASVS, NIST, CWE) of tests/fixtures/tiny."""
    return read_sections(TINY / "sections.jsonl")


@pytest.fixture
def loaded_db(db: Connection, tiny_topics: list[Topic], tiny_sections: list[Section]) -> Connection:
    """A fresh migrated database with the tiny fixture loaded."""
    load_records(db, tiny_topics, tiny_sections)
    return db
