"""The review queue and the saved decisions of the live service (week 3).

One row per mapping (migrations/002_mappings.sql): "pending" while the proposal waits
for a human, "decided" once the decision is saved. Since migrations/003_mapping_provenance.sql
the row also copies the proposal's embedding_model and prompt_version into columns of their
own, so plain SQL can filter by them (NULL on rows saved before that migration). The workflow
(compliance_mapper/workflow.py) only talks to the DecisionStore protocol, so unit tests
use InMemoryDecisionStore and the live service uses PostgresDecisionStore.

Plain SQL with psycopg 3, no ORM. The store is the source of truth for "is this mapping
still waiting?": the workflow asks it before resuming a paused run, and the write of a
decision only succeeds while the row is still pending, so a mapping is never decided twice.
"""

import threading
from collections.abc import Callable
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from typing import Any, Protocol

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from compliance_mapper.db import Connection
from compliance_mapper.live_models import (
    AlreadyDecidedError,
    MappingProposal,
    PendingReview,
    SavedDecision,
)

# Something that hands out one connection for a with-block and takes it back afterwards:
# a ConnectionPool's .connection method, or a function that opens a new connection.
ConnectionFactory = Callable[[], AbstractContextManager[Connection]]


class DecisionStore(Protocol):
    """Where the workflow keeps the review queue and the decisions."""

    def add_pending(self, thread_id: str, proposal: MappingProposal) -> None:
        """Put a proposal in the review queue (a second call for the same id does nothing)."""
        ...

    def save_decision(self, decision: SavedDecision) -> None:
        """Record a decision; raise AlreadyDecidedError if the mapping was already decided."""
        ...

    def get(self, thread_id: str) -> PendingReview | SavedDecision | None:
        """Return the mapping as it stands (pending or decided), or None if unknown."""
        ...

    def pending(self) -> list[PendingReview]:
        """Every mapping still waiting for a human, oldest first."""
        ...


class InMemoryDecisionStore:
    """A DecisionStore in a dict, for unit tests: same rules as the Postgres one.

    The lock keeps "decide only if still pending" a single step when an API test calls
    it from several threads, like the conditional UPDATE does in Postgres.
    """

    def __init__(self) -> None:
        """Start with no mappings."""
        self._rows: dict[str, PendingReview | SavedDecision] = {}
        self._lock = threading.Lock()

    def add_pending(self, thread_id: str, proposal: MappingProposal) -> None:
        """Queue the proposal now; keep the first entry if the id is already there.

        Same as INSERT ... ON CONFLICT DO NOTHING: a workflow step that runs twice (after
        a crash) must not reset an existing row.
        """
        with self._lock:
            if thread_id not in self._rows:
                self._rows[thread_id] = PendingReview(
                    thread_id=thread_id, proposal=proposal, created_at=datetime.now(UTC)
                )

    def save_decision(self, decision: SavedDecision) -> None:
        """Store the decision unless the mapping is already decided."""
        with self._lock:
            if isinstance(self._rows.get(decision.thread_id), SavedDecision):
                raise AlreadyDecidedError(f"mapping {decision.thread_id} was already decided")
            self._rows[decision.thread_id] = decision

    def get(self, thread_id: str) -> PendingReview | SavedDecision | None:
        """Return the stored mapping, or None."""
        with self._lock:
            return self._rows.get(thread_id)

    def pending(self) -> list[PendingReview]:
        """Pending mappings sorted by creation time (thread id breaks ties)."""
        with self._lock:
            waiting = [row for row in self._rows.values() if isinstance(row, PendingReview)]
        return sorted(waiting, key=lambda row: (row.created_at, row.thread_id))


INSERT_PENDING = """
INSERT INTO mappings (thread_id, query, proposal, status, embedding_model, prompt_version)
VALUES (%s, %s, %s, 'pending', %s, %s)
ON CONFLICT (thread_id) DO NOTHING
"""

# One statement does both cases: a new row for an auto-accepted mapping (never queued),
# or pending -> decided for a reviewed one. The row then holds exactly the SavedDecision
# (query and proposal too, with the proposal's embedding model and prompt version copied
# into their columns), as in the in-memory store. "WHERE mappings.status = 'pending'"
# makes the update skip a row that is already decided; then RETURNING gives no row, and
# the caller knows someone decided first. Postgres locks the row for this statement, so
# two reviewers at the same moment cannot both succeed.
SAVE_DECISION = """
INSERT INTO mappings
    (thread_id, query, proposal, status, action, cre_ids, reviewer, note, decided_at,
     embedding_model, prompt_version)
VALUES (%s, %s, %s, 'decided', %s, %s::text[], %s, %s, %s, %s, %s)
ON CONFLICT (thread_id) DO UPDATE SET
    query = EXCLUDED.query,
    proposal = EXCLUDED.proposal,
    embedding_model = EXCLUDED.embedding_model,
    prompt_version = EXCLUDED.prompt_version,
    status = 'decided',
    action = EXCLUDED.action,
    cre_ids = EXCLUDED.cre_ids,
    reviewer = EXCLUDED.reviewer,
    note = EXCLUDED.note,
    decided_at = EXCLUDED.decided_at
WHERE mappings.status = 'pending'
RETURNING thread_id
"""

MAPPING_COLUMNS = (
    "thread_id, query, proposal, status, created_at, action, cre_ids, reviewer, note, decided_at"
)
SELECT_ONE = f"SELECT {MAPPING_COLUMNS} FROM mappings WHERE thread_id = %s"
SELECT_PENDING = (
    f"SELECT {MAPPING_COLUMNS} FROM mappings WHERE status = 'pending' "
    "ORDER BY created_at, thread_id"
)


def pending_from_row(row: tuple[Any, ...]) -> PendingReview:
    """Turn a pending mappings row (columns as in MAPPING_COLUMNS) into a PendingReview."""
    thread_id, _query, proposal, _status, created_at = row[:5]
    return PendingReview(
        thread_id=thread_id,
        proposal=MappingProposal.model_validate(proposal),
        created_at=created_at,
    )


def decided_from_row(row: tuple[Any, ...]) -> SavedDecision:
    """Turn a decided mappings row (columns as in MAPPING_COLUMNS) into a SavedDecision."""
    thread_id, query, proposal, _status, _created_at = row[:5]
    action, cre_ids, reviewer, note, decided_at = row[5:]
    return SavedDecision(
        thread_id=thread_id,
        query=query,
        action=action,
        cre_ids=cre_ids,
        reviewer=reviewer,
        note=note,
        proposal=MappingProposal.model_validate(proposal),
        decided_at=decided_at,
    )


def mapping_from_row(row: tuple[Any, ...]) -> PendingReview | SavedDecision:
    """Read one mappings row as what it is: a pending review or a saved decision."""
    status = row[3]
    if status == "pending":
        return pending_from_row(row)
    return decided_from_row(row)


class PostgresDecisionStore:
    """The DecisionStore on the mappings table (migrations/002_mappings.sql).

    It never keeps a connection: every call borrows one and gives it back, because the
    HTTP API calls the store from several threads and a psycopg connection must not be
    used by two threads at once. Pass a psycopg_pool ConnectionPool (the live service), or
    a function that opens a new connection (tests). Each call runs one SQL statement, so
    it works with autocommit connections and with ones committed at the end of the block.
    """

    def __init__(self, connections: ConnectionPool[Connection] | ConnectionFactory) -> None:
        """Remember where connections come from (a pool's .connection, or the factory)."""
        if isinstance(connections, ConnectionPool):
            self._connection: ConnectionFactory = connections.connection
        else:
            self._connection = connections

    def add_pending(self, thread_id: str, proposal: MappingProposal) -> None:
        """Insert a pending row; do nothing if the thread id is already there."""
        with self._connection() as conn:
            conn.execute(
                INSERT_PENDING,
                (
                    thread_id,
                    proposal.query,
                    Jsonb(proposal.model_dump(mode="json")),
                    proposal.embedding_model,
                    proposal.prompt_version,
                ),
            )

    def save_decision(self, decision: SavedDecision) -> None:
        """Insert or complete the row as decided; raise AlreadyDecidedError if it was."""
        params = (
            decision.thread_id,
            decision.query,
            Jsonb(decision.proposal.model_dump(mode="json")),
            decision.action,
            decision.cre_ids,
            decision.reviewer,
            decision.note,
            decision.decided_at,
            decision.proposal.embedding_model,
            decision.proposal.prompt_version,
        )
        with self._connection() as conn:
            written = conn.execute(SAVE_DECISION, params).fetchone()
        if written is None:
            raise AlreadyDecidedError(f"mapping {decision.thread_id} was already decided")

    def get(self, thread_id: str) -> PendingReview | SavedDecision | None:
        """Read one mapping by thread id, or None if there is no such row."""
        with self._connection() as conn:
            row = conn.execute(SELECT_ONE, (thread_id,)).fetchone()
        return None if row is None else mapping_from_row(row)

    def pending(self) -> list[PendingReview]:
        """Read every pending row, oldest first."""
        with self._connection() as conn:
            rows = conn.execute(SELECT_PENDING).fetchall()
        return [pending_from_row(row) for row in rows]
