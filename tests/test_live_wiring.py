"""The real live wiring end to end: Postgres, the live index, the workflow and the HTTP API.

Only the embedder and the LLM are fakes (no model, no network); everything else is the
code the live service runs: the three migrations, PostgresSaver, PostgresDecisionStore,
step 1b over the live index, and step 5's prompt v4 with step 4's order and none_fit.
"""

import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("langgraph.checkpoint.postgres")

from fastapi.testclient import TestClient  # noqa: E402

from compliance_mapper.api import create_app  # noqa: E402
from compliance_mapper.config import MIGRATIONS_DIR  # noqa: E402
from compliance_mapper.db import apply_migrations, connect  # noqa: E402
from compliance_mapper.embed_topics import embed_live_variant  # noqa: E402
from compliance_mapper.embedding import FakeEmbedder  # noqa: E402
from compliance_mapper.live_wiring import LiveServices, build_live_services  # noqa: E402
from compliance_mapper.loader import load_records  # noqa: E402
from compliance_mapper.records import Section, Topic  # noqa: E402

pytestmark = pytest.mark.db
FAKE = "fake"
QUERY = "Administrative logins require a one-time password"
TOKEN = "made-up-live-wiring-test-token-0123456789"  # never a real token


def fake_llm(prompt: str) -> dict[str, Any]:
    """Answer prompt v4: A is a match (0.9), every other letter no_match; none_fit false."""
    letters = re.findall(r"^Candidate ([A-J]):$", prompt, flags=re.MULTILINE)
    judgements = [
        {"label": letter, "verdict": "match" if letter == "A" else "no_match", "confidence": 0.9}
        for letter in letters
    ]
    assert "none_fit" in prompt  # the live service asks step 5's prompt v4
    return {"parsed": {"judgements": judgements, "none_fit": False}, "parsing_error": None}


@pytest.fixture
def ready_url(empty_db_url: str, tiny_topics: list[Topic], tiny_sections: list[Section]) -> str:
    """A throwaway database with every migration, the tiny data and its live index."""
    with connect(empty_db_url) as conn:
        apply_migrations(conn)
        load_records(conn, tiny_topics, tiny_sections)
        embed_live_variant(conn, FakeEmbedder(), FAKE, batch_size=4)
    return empty_db_url


def build(url: str) -> LiveServices:
    """The real wiring with a fake embedder, a fake LLM and no tracing."""
    return build_live_services(
        url=url,
        embedder=FakeEmbedder(),
        model_name=FAKE,
        llms=[("fake/llm", fake_llm)],
        callbacks=[],
    )


@pytest.fixture
def services(ready_url: str) -> Iterator[LiveServices]:
    """Built services, closed after the test."""
    built = build(ready_url)
    yield built
    built.close()


def test_map_review_and_topic_through_the_api(services: LiveServices) -> None:
    app = create_app(services.workflow, services.topic_lookup, TOKEN)
    assert TestClient(app).get("/review").status_code == 401  # no token, no queue
    client = TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"})
    mapped = client.post("/map", json={"query": QUERY}).json()
    assert mapped["status"] == "pending_review"
    proposal = mapped["pending"]["proposal"]
    assert proposal["verifier"] == "fake/llm"
    assert proposal["none_fit"] is False
    assert proposal["auto_accepted"] is False  # no threshold: every mapping is reviewed
    assert (proposal["embedding_model"], proposal["prompt_version"]) == (FAKE, "v4")
    top = proposal["candidates"][0]
    assert (top["cre_id"], top["verdict"], top["retriever_rank"]) == ("100-002", "match", 1)

    thread_id = mapped["pending"]["thread_id"]
    assert [p["thread_id"] for p in client.get("/review").json()] == [thread_id]
    decision = {"action": "accept", "cre_ids": ["100-002"], "reviewer": "tester"}
    saved = client.post(f"/review/{thread_id}", json=decision).json()
    assert (saved["action"], saved["cre_ids"]) == ("accept", ["100-002"])
    assert client.get("/review").json() == []
    assert client.post(f"/review/{thread_id}", json=decision).status_code == 409

    topic = client.get("/topics/100-002").json()
    assert topic["name"] == "Multi-factor authentication"
    assert client.get("/topics/999-999").status_code == 404


def test_a_pending_review_survives_a_restart(ready_url: str) -> None:
    first = build(ready_url)
    pending = first.workflow.start(QUERY)
    first.close()

    second = build(ready_url)
    try:
        assert [p.thread_id for p in second.workflow.pending()] == [pending.thread_id]
        from compliance_mapper.live_models import ReviewDecision

        saved = second.workflow.review(
            pending.thread_id, ReviewDecision(action="correct", cre_ids=["100-001"], reviewer="t")
        )
        assert (saved.action, saved.cre_ids) == ("correct", ["100-001"])
    finally:
        second.close()


def test_refuses_without_the_live_index(
    empty_db_url: str, tiny_topics: list[Topic], tiny_sections: list[Section]
) -> None:
    with connect(empty_db_url) as conn:
        apply_migrations(conn)
        load_records(conn, tiny_topics, tiny_sections)
    with pytest.raises(RuntimeError, match="no live index"):
        build(empty_db_url)


def test_refuses_without_the_migrations(empty_db_url: str) -> None:
    with pytest.raises(SystemExit, match="002_mappings.sql"):
        build(empty_db_url)


def test_refuses_a_database_migrated_before_003(empty_db_url: str, tmp_path: Path) -> None:
    """A database set up before 2026-12-09 must get migration 003 before the service starts."""
    for name in ("001_core.sql", "002_mappings.sql"):
        shutil.copy(MIGRATIONS_DIR / name, tmp_path / name)
    with connect(empty_db_url) as conn:
        apply_migrations(conn, tmp_path)
    with pytest.raises(SystemExit, match=r"\['003_mapping_provenance.sql'\]"):
        build(empty_db_url)


def test_refuses_while_langsmith_tracing_is_exported(
    ready_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    with pytest.raises(SystemExit, match="LANGSMITH_TRACING"):
        build(ready_url)


def test_the_pool_replaces_a_connection_the_server_closed(empty_db_url: str) -> None:
    """After Postgres closes a pooled connection (as a restart does), the next use works.

    The pool holds one connection (min_size=1). The test ends that connection's server
    process from outside with pg_terminate_backend, the way a server restart ends it, and
    waits until it is gone. Then it asks the pool for a connection: open_pool's check finds
    the dead one, drops it and hands out a new one, so the query works instead of raising
    psycopg.OperationalError ("server closed the connection unexpectedly"), as the live
    API did on 2026-12-09.
    """
    import psycopg

    from compliance_mapper.live_wiring import open_pool

    pool = open_pool(empty_db_url, {"autocommit": True})
    try:
        with pool.connection() as conn:
            dead_pid = conn.info.backend_pid
        with psycopg.connect(empty_db_url, autocommit=True) as admin:
            # the timeout (ms) makes Postgres wait until the process has really ended
            ended = admin.execute("SELECT pg_terminate_backend(%s, 5000)", (dead_pid,)).fetchone()
        assert ended == (True,)

        with pool.connection() as conn:
            assert conn.execute("SELECT 1").fetchone() == (1,)
            assert conn.info.backend_pid != dead_pid
    finally:
        pool.close()


def test_lazy_embedder_loads_the_model_once_on_first_use() -> None:
    """A process that only reviews never loads the model (one model at a time, 8 GB)."""
    from compliance_mapper.live_wiring import LazyEmbedder

    loads: list[int] = []

    def load() -> FakeEmbedder:
        """Count the loads."""
        loads.append(1)
        return FakeEmbedder()

    lazy = LazyEmbedder(load)
    assert loads == []
    first = lazy.embed(["admin login"])
    second = lazy.embed(["admin login"])
    assert loads == [1]
    assert first.shape == (1, lazy.dim) and (first == second).all()


def test_lazy_embedder_refuses_a_model_of_the_wrong_size() -> None:
    from compliance_mapper.live_wiring import LazyEmbedder

    lazy = LazyEmbedder(lambda: FakeEmbedder(dim=8))
    with pytest.raises(ValueError, match="8-dim"):
        lazy.embed(["x"])
