"""The review queue / decision store: in memory (unit) and on Postgres (db tests)."""

from datetime import UTC, datetime
from functools import partial

import psycopg
import pytest
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from compliance_mapper.db import Connection, connect
from compliance_mapper.decisions import (
    DecisionStore,
    InMemoryDecisionStore,
    PostgresDecisionStore,
    mapping_from_row,
)
from compliance_mapper.live_models import (
    AlreadyDecidedError,
    Candidate,
    MappingProposal,
    PendingReview,
    SavedDecision,
)


def proposal(query: str = "All admin logins need an OTP") -> MappingProposal:
    """A small proposal with two judged candidates."""
    return MappingProposal(
        query=query,
        candidates=[
            Candidate(
                cre_id="222-222", name="MFA", retriever_rank=2, verdict="match", confidence=0.9
            ),
            Candidate(
                cre_id="111-111", name="Auth", retriever_rank=1, verdict="related", confidence=0.6
            ),
        ],
        verifier="fake/judge",
        verifier_error=None,
        auto_accept_threshold=None,
        auto_accepted=False,
        embedding_model="step6-seed1",
        prompt_version="v4",
    )


def decision(
    thread_id: str,
    action: str = "accept",
    cre_ids: list[str] | None = None,
    query: str = "All admin logins need an OTP",
) -> SavedDecision:
    """A saved decision on proposal(query) for this thread."""
    return SavedDecision.model_validate(
        {
            "thread_id": thread_id,
            "query": query,
            "action": action,
            "cre_ids": ["222-222"] if cre_ids is None else cre_ids,
            "reviewer": "alice",
            "note": "looks right",
            "proposal": proposal(query),
            "decided_at": datetime(2026, 12, 3, 10, 30, 15, 123456, tzinfo=UTC),
        }
    )


def check_queue_then_decide(store: DecisionStore) -> None:
    """The same story for every store: queue two, decide one, refuse a second decision."""
    assert store.get("t-a") is None
    store.add_pending("t-a", proposal("first"))
    store.add_pending("t-b", proposal("second"))
    store.add_pending("t-a", proposal("changed"))  # a repeated write keeps the first row

    first = store.get("t-a")
    assert isinstance(first, PendingReview)
    assert first.proposal == proposal("first")
    assert first.created_at.tzinfo is not None
    assert [p.thread_id for p in store.pending()] == ["t-a", "t-b"]  # oldest first

    saved = decision("t-a", query="first")
    store.save_decision(saved)
    assert store.get("t-a") == saved
    assert [p.thread_id for p in store.pending()] == ["t-b"]

    with pytest.raises(AlreadyDecidedError):
        store.save_decision(decision("t-a", action="reject", cre_ids=[], query="first"))
    assert store.get("t-a") == saved  # the first decision stays


def check_reject_and_auto_accept(store: DecisionStore) -> None:
    """A reject stores no topics; an auto-accept is saved without ever being queued."""
    store.add_pending("t-r", proposal())
    rejected = decision("t-r", action="reject", cre_ids=[])
    store.save_decision(rejected)
    assert store.get("t-r") == rejected

    auto = decision("t-auto", action="auto_accept").model_copy(
        update={"reviewer": "auto", "note": None}
    )
    store.save_decision(auto)
    assert store.get("t-auto") == auto
    assert store.pending() == []


def test_in_memory_store_queue_then_decide() -> None:
    """The in-memory store follows the queue rules."""
    check_queue_then_decide(InMemoryDecisionStore())


def test_in_memory_store_reject_and_auto_accept() -> None:
    """The in-memory store keeps rejects and auto-accepts."""
    check_reject_and_auto_accept(InMemoryDecisionStore())


def test_mapping_from_row_reads_both_states() -> None:
    """A row becomes a PendingReview or a SavedDecision depending on its status."""
    created = datetime(2026, 12, 3, 9, 0, tzinfo=UTC)
    dumped = proposal().model_dump(mode="json")
    pending_row = ("t-1", "q", dumped, "pending", created, None, None, None, None, None)
    assert mapping_from_row(pending_row) == PendingReview(
        thread_id="t-1", proposal=proposal(), created_at=created
    )
    saved = decision("t-1")
    decided_row = (
        "t-1",
        saved.query,
        dumped,
        "decided",
        created,
        saved.action,
        saved.cre_ids,
        saved.reviewer,
        saved.note,
        saved.decided_at,
    )
    assert mapping_from_row(decided_row) == saved


@pytest.mark.db
def test_postgres_store_queue_then_decide(db: Connection, empty_db_url: str) -> None:
    """Postgres store, one new connection per call (the test factory)."""
    check_queue_then_decide(PostgresDecisionStore(partial(connect, empty_db_url)))


@pytest.mark.db
def test_postgres_store_reject_and_auto_accept(db: Connection, empty_db_url: str) -> None:
    """Postgres store: '{}' for a reject, a direct insert for an auto-accept."""
    store = PostgresDecisionStore(partial(connect, empty_db_url))
    check_reject_and_auto_accept(store)
    row = db.execute("SELECT cre_ids, status FROM mappings WHERE thread_id = 't-r'").fetchone()
    assert row == ([], "decided")


@pytest.mark.db
def test_postgres_store_copies_model_and_prompt_into_columns(
    db: Connection, empty_db_url: str
) -> None:
    """Pending and decided rows carry the proposal's embedding model and prompt version."""
    store = PostgresDecisionStore(partial(connect, empty_db_url))
    store.add_pending("t-p", proposal())
    store.save_decision(decision("t-auto", action="auto_accept"))  # a direct insert
    store.add_pending("t-d", proposal())
    store.save_decision(decision("t-d"))  # pending -> decided
    rows = db.execute(
        "SELECT thread_id, status, embedding_model, prompt_version FROM mappings ORDER BY 1"
    ).fetchall()
    assert rows == [
        ("t-auto", "decided", "step6-seed1", "v4"),
        ("t-d", "decided", "step6-seed1", "v4"),
        ("t-p", "pending", "step6-seed1", "v4"),
    ]


@pytest.mark.db
def test_a_pre_6b_row_keeps_null_and_reads_as_none(db: Connection, empty_db_url: str) -> None:
    """A row saved before migration 003 has neither field: NULL columns, None when read."""
    old = proposal().model_dump(mode="json")
    del old["embedding_model"], old["prompt_version"]
    db.execute(
        "INSERT INTO mappings (thread_id, query, proposal, status) VALUES (%s, %s, %s, 'pending')",
        ("t-old", old["query"], Jsonb(old)),
    )
    row = db.execute(
        "SELECT embedding_model, prompt_version FROM mappings WHERE thread_id = 't-old'"
    ).fetchone()
    assert row == (None, None)
    pending = PostgresDecisionStore(partial(connect, empty_db_url)).get("t-old")
    assert isinstance(pending, PendingReview)
    assert (pending.proposal.embedding_model, pending.proposal.prompt_version) == (None, None)


@pytest.mark.db
def test_a_pre_6b_row_decided_after_003_stays_null(db: Connection, empty_db_url: str) -> None:
    """Deciding an old pending row writes its proposal back with null fields: still NULL."""
    old = proposal().model_copy(update={"embedding_model": None, "prompt_version": None})
    dumped = old.model_dump(mode="json")
    del dumped["embedding_model"], dumped["prompt_version"]
    db.execute(
        "INSERT INTO mappings (thread_id, query, proposal, status) VALUES (%s, %s, %s, 'pending')",
        ("t-old", old.query, Jsonb(dumped)),
    )
    store = PostgresDecisionStore(partial(connect, empty_db_url))
    pending = store.get("t-old")
    assert isinstance(pending, PendingReview)
    saved = decision("t-old").model_copy(update={"proposal": pending.proposal})
    store.save_decision(saved)
    row = db.execute(
        "SELECT status, embedding_model, prompt_version, proposal ->> 'embedding_model' "
        "FROM mappings WHERE thread_id = 't-old'"
    ).fetchone()
    assert row == ("decided", None, None, None)
    assert store.get("t-old") == saved


@pytest.mark.db
def test_mappings_table_refuses_a_column_that_differs_from_the_proposal(db: Connection) -> None:
    """Each column is a copy of the proposal's field: the CHECKs refuse a mismatch."""
    dumped = Jsonb(proposal().model_dump(mode="json"))
    insert = (
        "INSERT INTO mappings (thread_id, query, proposal, status, embedding_model, "
        "prompt_version) VALUES (%s, 'q', %s, 'pending', %s, %s)"
    )
    with pytest.raises(psycopg.errors.CheckViolation):
        db.execute(insert, ("t-m", dumped, "BAAI/bge-m3", "v4"))  # proposal says step6-seed1
    with pytest.raises(psycopg.errors.CheckViolation):
        db.execute(insert, ("t-v", dumped, "step6-seed1", None))  # proposal says v4


@pytest.mark.db
def test_postgres_store_with_connection_pool(db: Connection, empty_db_url: str) -> None:
    """The live service passes a ConnectionPool; the store borrows from it per call."""
    with ConnectionPool(
        empty_db_url, kwargs={"autocommit": True}, min_size=1, max_size=2, open=False
    ) as pool:
        store = PostgresDecisionStore(pool)
        check_queue_then_decide(store)


@pytest.mark.db
def test_mappings_table_refuses_half_decided_rows(db: Connection) -> None:
    """The table's CHECK keeps a row either fully pending or fully decided."""
    with pytest.raises(psycopg.errors.CheckViolation):
        db.execute(
            "INSERT INTO mappings (thread_id, query, proposal, status) "
            "VALUES ('t-x', 'q', '{}', 'decided')"
        )
    with pytest.raises(psycopg.errors.CheckViolation):
        db.execute(
            "INSERT INTO mappings (thread_id, query, proposal, status, action) "
            "VALUES ('t-y', 'q', '{}', 'pending', 'accept')"
        )
