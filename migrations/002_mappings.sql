-- Live service (week 3): the human-review queue and the saved decisions, one row per mapping.
-- Written and read only by compliance_mapper/decisions.py (PostgresDecisionStore).
-- Applied once by compliance_mapper/db.py (recorded in schema_migrations).
--
-- A row starts as 'pending' when the workflow pauses for a human, and becomes 'decided'
-- when the decision is saved. An auto-accepted mapping is inserted as 'decided' directly.
-- The workflow's own run state (LangGraph checkpoints) lives in the checkpointer's tables,
-- which PostgresSaver.setup() creates; this table is the queue and the record of decisions.

CREATE TABLE mappings (
    thread_id   text PRIMARY KEY,           -- the LangGraph thread id of the mapping run
    query       text NOT NULL,              -- the security rule as the user wrote it
    proposal    jsonb NOT NULL,             -- MappingProposal.model_dump(mode="json")
    status      text NOT NULL CHECK (status IN ('pending', 'decided')),
    created_at  timestamptz NOT NULL DEFAULT now(),
    -- The decision (SavedDecision). NULL while pending, all set once decided.
    action      text CHECK (action IN ('accept', 'reject', 'correct', 'auto_accept')),
    cre_ids     text[],                     -- '{}' for reject
    reviewer    text,                       -- 'auto' for auto_accept
    note        text,                       -- optional, may stay NULL when decided
    decided_at  timestamptz,
    -- A pending row has no decision; a decided row has a complete one.
    CHECK (
        (status = 'pending'
            AND action IS NULL AND cre_ids IS NULL AND reviewer IS NULL
            AND note IS NULL AND decided_at IS NULL)
        OR (status = 'decided'
            AND action IS NOT NULL AND cre_ids IS NOT NULL AND reviewer IS NOT NULL
            AND decided_at IS NOT NULL)
    )
);
