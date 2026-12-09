"""The LangGraph mapping workflow, with fake retrieve/verify functions.

Unit tests use LangGraph's InMemorySaver and the in-memory decision store. The db tests
use PostgresSaver and PostgresDecisionStore on a throwaway database, including a restart:
a mapping started by one workflow object is reviewed by a brand-new one.
"""

from functools import partial
from typing import Any
from uuid import UUID

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver

from compliance_mapper.db import Connection, connect
from compliance_mapper.decisions import DecisionStore, InMemoryDecisionStore, PostgresDecisionStore
from compliance_mapper.live_models import (
    AlreadyDecidedError,
    Candidate,
    InvalidDecisionError,
    MappingProposal,
    MappingWorkflow,
    PendingReview,
    ReviewDecision,
    SavedDecision,
    UnknownThreadError,
    Verdict,
    VerifierResult,
    VerifyFn,
)
from compliance_mapper.workflow import (
    LangGraphWorkflow,
    check_decision,
    top_is_auto_accepted,
)

QUERY = "All admin logins need an OTP"
RETRIEVED = [("111-111", "Authentication"), ("222-222", "MFA"), ("333-333", "Logging")]
KNOWN_TOPICS = {"111-111", "222-222", "333-333", "444-444"}  # 444-444 exists, never proposed
EMBEDDING_MODEL = "fake-embedder"  # what the workflow writes into every proposal
PROMPT_VERSION = "v4"


class FakeRetriever:
    """Returns the same three candidates for any query and counts its calls."""

    def __init__(self) -> None:
        """No calls yet."""
        self.queries: list[str] = []

    def __call__(self, query: str) -> list[Candidate]:
        """Record the query; return RETRIEVED in retriever order."""
        self.queries.append(query)
        return [
            Candidate(cre_id=cre_id, name=name, retriever_rank=rank)
            for rank, (cre_id, name) in enumerate(RETRIEVED, start=1)
        ]


def make_verify(
    top_verdict: Verdict, top_confidence: float, none_fit: bool | None = False
) -> VerifyFn:
    """A fake verifier: moves the retriever's #2 to the top with the given judgement."""

    def verify(query: str, candidates: list[Candidate]) -> VerifierResult:
        """Reorder (#2 first) and judge; the others are confident no_match."""
        reordered = [candidates[1], candidates[0], *candidates[2:]]
        judged = [
            reordered[0].model_copy(update={"verdict": top_verdict, "confidence": top_confidence})
        ]
        judged += [
            c.model_copy(update={"verdict": "no_match", "confidence": 0.8}) for c in reordered[1:]
        ]
        return VerifierResult(
            candidates=judged, verifier="fake/judge", verifier_error=None, none_fit=none_fit
        )

    return verify


def failed_verify(query: str, candidates: list[Candidate]) -> VerifierResult:
    """A fake verifier that got no usable answer: retriever order, no verdicts."""
    return VerifierResult(candidates=candidates, verifier=None, verifier_error="no usable answer")


def make_workflow(
    threshold: float | None = None,
    verify: VerifyFn | None = None,
    store: DecisionStore | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    retrieve: FakeRetriever | None = None,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> LangGraphWorkflow:
    """A workflow on fakes; by default a confident match on top and no threshold."""
    return LangGraphWorkflow(
        retrieve=retrieve or FakeRetriever(),
        verify=verify or make_verify("match", 0.95),
        threshold=threshold,
        topic_exists=lambda cre_id: cre_id in KNOWN_TOPICS,
        checkpointer=checkpointer or InMemorySaver(),
        store=store or InMemoryDecisionStore(),
        embedding_model=EMBEDDING_MODEL,
        prompt_version=PROMPT_VERSION,
        callbacks=callbacks,
    )


def start_pending(workflow: MappingWorkflow, query: str = QUERY) -> PendingReview:
    """Start a mapping that must wait for a human; return its pending review."""
    started = workflow.start(query)
    assert isinstance(started, PendingReview)
    return started


def accept(*cre_ids: str) -> ReviewDecision:
    """An accept decision by reviewer alice."""
    return ReviewDecision(action="accept", cre_ids=list(cre_ids), reviewer="alice", note="ok")


# ---- pure helpers ----


def proposal_with_top(verdict: Verdict | None, confidence: float | None) -> MappingProposal:
    """A proposal whose #1 candidate has this verdict and confidence."""
    top = Candidate(
        cre_id="222-222", name="MFA", retriever_rank=2, verdict=verdict, confidence=confidence
    )
    return MappingProposal(
        query=QUERY,
        candidates=[top],
        verifier="fake/judge",
        verifier_error=None,
        auto_accept_threshold=None,
        auto_accepted=False,
    )


def test_top_is_auto_accepted_rule() -> None:
    """Only a "match" at or above a set threshold; never without a threshold or verdict."""
    match_09 = proposal_with_top("match", 0.9).candidates
    assert top_is_auto_accepted(match_09, False, 0.9)  # >= threshold
    assert top_is_auto_accepted(match_09, None, 0.9)  # no none_fit field: step 4's rule
    assert not top_is_auto_accepted(match_09, True, 0.9)  # the verifier says none fits
    assert not top_is_auto_accepted(match_09, False, 0.91)
    assert not top_is_auto_accepted(match_09, False, None)
    assert not top_is_auto_accepted(proposal_with_top("related", 0.99).candidates, False, 0.5)
    assert not top_is_auto_accepted(proposal_with_top("no_match", 0.99).candidates, False, 0.5)
    assert not top_is_auto_accepted(proposal_with_top(None, None).candidates, False, 0.5)
    assert not top_is_auto_accepted(proposal_with_top("match", None).candidates, False, 0.5)
    assert not top_is_auto_accepted([], False, 0.5)


def test_check_decision() -> None:
    """accept: proposed ids only; correct: existing ids only; reject: always fits."""
    proposed = proposal_with_top("match", 0.9)
    exists = KNOWN_TOPICS.__contains__
    check_decision(proposed, accept("222-222"), exists)
    check_decision(proposed, ReviewDecision(action="reject", reviewer="alice"), exists)
    check_decision(
        proposed, ReviewDecision(action="correct", cre_ids=["444-444"], reviewer="alice"), exists
    )
    with pytest.raises(InvalidDecisionError, match="not proposed"):
        check_decision(proposed, accept("222-222", "444-444"), exists)
    with pytest.raises(InvalidDecisionError, match="do not exist"):
        check_decision(
            proposed, ReviewDecision(action="correct", cre_ids=["999-999"], reviewer="a"), exists
        )


# ---- the workflow ----


def test_start_without_threshold_waits_for_review() -> None:
    """Threshold None: even a confident match goes to the review queue."""
    retriever = FakeRetriever()
    # Typed as the protocol: mypy checks that LangGraphWorkflow implements MappingWorkflow.
    workflow: MappingWorkflow = make_workflow(threshold=None, retrieve=retriever)
    pending = start_pending(workflow)

    proposal = pending.proposal
    assert proposal.query == QUERY
    assert [c.cre_id for c in proposal.candidates] == ["222-222", "111-111", "333-333"]
    assert proposal.candidates[0].verdict == "match"
    assert proposal.verifier == "fake/judge"
    assert proposal.auto_accept_threshold is None
    assert proposal.auto_accepted is False
    assert workflow.pending() == [pending]
    assert retriever.queries == [QUERY]


def test_pending_is_oldest_first() -> None:
    """Two mappings wait in the order they were started."""
    workflow = make_workflow()
    first = start_pending(workflow, "rule one")
    second = start_pending(workflow, "rule two")
    assert first.thread_id != second.thread_id
    assert [p.proposal.query for p in workflow.pending()] == ["rule one", "rule two"]


def test_review_accept_saves_and_does_not_rerun_retrieval() -> None:
    """accept: saved with the reviewer's ids; resuming does not call retrieve again."""
    retriever = FakeRetriever()
    store = InMemoryDecisionStore()
    workflow = make_workflow(retrieve=retriever, store=store)
    pending = start_pending(workflow)

    saved = workflow.review(pending.thread_id, accept("222-222", "111-111"))
    assert saved.thread_id == pending.thread_id
    assert saved.query == QUERY
    assert saved.action == "accept"
    assert saved.cre_ids == ["222-222", "111-111"]
    assert saved.reviewer == "alice"
    assert saved.note == "ok"
    assert saved.proposal == pending.proposal
    assert saved.decided_at.tzinfo is not None
    assert store.get(pending.thread_id) == saved
    assert workflow.pending() == []
    assert retriever.queries == [QUERY]


def test_review_reject_and_correct() -> None:
    """reject saves no ids; correct saves an existing topic that was not proposed."""
    workflow = make_workflow()
    to_reject = start_pending(workflow, "rule one")
    to_correct = start_pending(workflow, "rule two")

    rejected = workflow.review(
        to_reject.thread_id, ReviewDecision(action="reject", reviewer="bob", note="none fit")
    )
    assert (rejected.action, rejected.cre_ids, rejected.note) == ("reject", [], "none fit")

    corrected = workflow.review(
        to_correct.thread_id, ReviewDecision(action="correct", cre_ids=["444-444"], reviewer="bob")
    )
    assert (corrected.action, corrected.cre_ids, corrected.note) == ("correct", ["444-444"], None)
    assert workflow.pending() == []


def test_review_errors() -> None:
    """Unknown thread, already decided, and decisions that do not fit the proposal."""
    workflow = make_workflow()
    pending = start_pending(workflow)

    with pytest.raises(UnknownThreadError):
        workflow.review("no-such-thread", accept("222-222"))
    with pytest.raises(InvalidDecisionError):
        workflow.review(pending.thread_id, accept("444-444"))  # exists, but not proposed
    with pytest.raises(InvalidDecisionError):
        workflow.review(
            pending.thread_id,
            ReviewDecision(action="correct", cre_ids=["999-999"], reviewer="alice"),
        )

    workflow.review(pending.thread_id, accept("222-222"))
    with pytest.raises(AlreadyDecidedError):
        workflow.review(pending.thread_id, accept("222-222"))


def test_refused_decision_keeps_the_run_paused() -> None:
    """A refused decision never reaches the paused run: a valid one still works after it."""
    workflow = make_workflow()
    pending = start_pending(workflow)
    with pytest.raises(InvalidDecisionError):
        workflow.review(pending.thread_id, accept("444-444"))
    assert workflow.pending() == [pending]

    saved = workflow.review(
        pending.thread_id, ReviewDecision(action="correct", cre_ids=["444-444"], reviewer="alice")
    )
    assert (saved.action, saved.cre_ids) == ("correct", ["444-444"])


def test_auto_accept_with_threshold() -> None:
    """A threshold and a confident match on top: saved as auto_accept, never queued."""
    store = InMemoryDecisionStore()
    workflow = make_workflow(threshold=0.8, verify=make_verify("match", 0.9), store=store)
    saved = workflow.start(QUERY)

    assert isinstance(saved, SavedDecision)
    assert saved.action == "auto_accept"
    assert saved.reviewer == "auto"
    assert saved.cre_ids == ["222-222"]
    assert saved.note is None
    assert saved.proposal.auto_accept_threshold == 0.8
    assert saved.proposal.auto_accepted is True
    assert store.get(saved.thread_id) == saved
    assert workflow.pending() == []
    with pytest.raises(AlreadyDecidedError):
        workflow.review(saved.thread_id, accept("222-222"))


@pytest.mark.parametrize(
    ("threshold", "verify"),
    [
        (None, make_verify("match", 0.99)),  # no threshold: never
        (0.8, make_verify("match", 0.7)),  # below the threshold
        (0.8, make_verify("related", 0.99)),  # confident, but not a match
        (0.8, make_verify("match", 0.99, none_fit=True)),  # the verifier says none fits
        (0.8, failed_verify),  # the verifier gave no usable answer
    ],
)
def test_no_auto_accept_goes_to_review(threshold: float | None, verify: VerifyFn) -> None:
    """Everything that does not pass the auto-accept rule waits for a human."""
    workflow = make_workflow(threshold=threshold, verify=verify)
    pending = start_pending(workflow)
    assert pending.proposal.auto_accept_threshold == threshold
    assert pending.proposal.auto_accepted is False


def test_none_fit_reaches_the_proposal_and_the_saved_decision() -> None:
    """The verifier's none_fit is kept in the pending proposal and in the decision saved on it."""
    workflow = make_workflow(verify=make_verify("related", 0.6, none_fit=True))
    pending = start_pending(workflow)
    assert pending.proposal.none_fit is True
    saved = workflow.review(pending.thread_id, ReviewDecision(action="reject", reviewer="bob"))
    assert saved.proposal.none_fit is True


def test_a_proposal_saved_before_none_fit_existed_still_reads() -> None:
    """Rows written before the switch to step 6b have no none_fit: they read as None."""
    old = proposal_with_top("match", 0.9).model_dump(mode="json")
    del old["none_fit"]
    assert MappingProposal.model_validate(old).none_fit is None


def test_every_proposal_says_which_model_and_prompt_made_it() -> None:
    """The workflow's embedding model and prompt version reach the proposal and the decision."""
    workflow = make_workflow()
    pending = start_pending(workflow)
    assert (pending.proposal.embedding_model, pending.proposal.prompt_version) == (
        EMBEDDING_MODEL,
        PROMPT_VERSION,
    )
    saved = workflow.review(pending.thread_id, accept("222-222"))
    assert (saved.proposal.embedding_model, saved.proposal.prompt_version) == (
        EMBEDDING_MODEL,
        PROMPT_VERSION,
    )


def test_a_proposal_saved_before_the_provenance_fields_still_reads() -> None:
    """Pre-6b rows have neither field (migration 003): they read as None, not as an error."""
    old = proposal_with_top("match", 0.9).model_dump(mode="json")
    del old["embedding_model"], old["prompt_version"]
    proposal = MappingProposal.model_validate(old)
    assert (proposal.embedding_model, proposal.prompt_version) == (None, None)


def test_failed_verifier_keeps_retriever_order() -> None:
    """With no verifier answer the proposal says why and keeps the retriever's order."""
    pending = start_pending(make_workflow(threshold=0.8, verify=failed_verify))
    assert pending.proposal.verifier is None
    assert pending.proposal.verifier_error == "no usable answer"
    assert pending.proposal.none_fit is None
    assert [c.cre_id for c in pending.proposal.candidates] == ["111-111", "222-222", "333-333"]


class NodeRecorder(BaseCallbackHandler):
    """A callback handler that writes down the name of every chain run it sees."""

    def __init__(self) -> None:
        """No runs seen yet."""
        super().__init__()
        self.names: list[str] = []

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Record the run's name (LangGraph names each node's run after the node)."""
        self.names.append(str(kwargs.get("name")))


def test_callbacks_see_every_graph_run() -> None:
    """The callbacks (the LangSmith tracer, live) are passed to start and to review."""
    recorder = NodeRecorder()
    workflow = make_workflow(callbacks=[recorder])
    pending = start_pending(workflow)
    assert {"retrieve", "verify", "queue_for_review", "human_review"} <= set(recorder.names)
    assert "save" not in recorder.names

    workflow.review(pending.thread_id, accept("222-222"))
    assert "save" in recorder.names


def test_pending_row_without_paused_run_is_saved_directly() -> None:
    """A queued mapping whose run is not paused (start failed after queueing) still gets
    its decision: the store is the record of truth, so nothing stays stuck in the queue."""
    store = InMemoryDecisionStore()
    workflow = make_workflow(store=store)
    store.add_pending("orphan", proposal_with_top("match", 0.9))
    saved = workflow.review("orphan", accept("222-222"))
    assert (saved.thread_id, saved.action, saved.cre_ids) == ("orphan", "accept", ["222-222"])
    assert workflow.pending() == []
    with pytest.raises(AlreadyDecidedError):
        workflow.review("orphan", accept("222-222"))


class FailsOnceStore(InMemoryDecisionStore):
    """save_decision fails the first time (e.g. the database dropped the connection)."""

    def __init__(self) -> None:
        """Not failed yet."""
        super().__init__()
        self.failed = False

    def save_decision(self, decision: SavedDecision) -> None:
        """Raise OSError once, then save normally."""
        if not self.failed:
            self.failed = True
            raise OSError("connection lost")
        super().save_decision(decision)


def test_a_failed_save_does_not_leave_the_mapping_stuck() -> None:
    """The save node fails after the resume used up the pause; the next review still works."""
    store = FailsOnceStore()
    workflow = make_workflow(store=store)
    pending = start_pending(workflow)
    with pytest.raises(OSError, match="connection lost"):
        workflow.review(pending.thread_id, accept("222-222"))
    assert [p.thread_id for p in workflow.pending()] == [pending.thread_id]
    saved = workflow.review(pending.thread_id, accept("111-111"))
    assert saved.cre_ids == ["111-111"]
    assert workflow.pending() == []


def test_start_strips_the_query() -> None:
    """A leading newline would leave the keyword search's first line empty."""
    retrieve = FakeRetriever()
    pending = start_pending(make_workflow(retrieve=retrieve), "\n  " + QUERY + "  \n")
    assert retrieve.queries == [QUERY]
    assert pending.proposal.query == QUERY


class StaleReadStore(InMemoryDecisionStore):
    """Gives one planted, out-of-date answer to get(), then the real ones."""

    def __init__(self) -> None:
        """Nothing planted yet."""
        super().__init__()
        self.stale: dict[str, PendingReview] = {}

    def get(self, thread_id: str) -> PendingReview | SavedDecision | None:
        """Return the planted answer once, if there is one; else the stored mapping."""
        if thread_id in self.stale:
            return self.stale.pop(thread_id)
        return super().get(thread_id)


def test_review_that_read_too_early_is_already_decided() -> None:
    """Reviewer 2 read "pending" before reviewer 1 finished: AlreadyDecidedError, not a crash."""
    store = StaleReadStore()
    workflow = make_workflow(store=store)
    pending = start_pending(workflow)
    workflow.review(pending.thread_id, accept("222-222"))  # reviewer 1

    store.stale[pending.thread_id] = pending  # what reviewer 2 read a moment earlier
    with pytest.raises(AlreadyDecidedError):
        workflow.review(pending.thread_id, accept("111-111"))
    saved = store.get(pending.thread_id)
    assert isinstance(saved, SavedDecision)
    assert saved.cre_ids == ["222-222"]


class LosesTheRaceStore(InMemoryDecisionStore):
    """A rival decision lands just before ours is written (both runs were resumed)."""

    def save_decision(self, decision: SavedDecision) -> None:
        """Save the rival's decision first, then try ours (which must be refused)."""
        super().save_decision(decision.model_copy(update={"reviewer": "rival"}))
        super().save_decision(decision)


def test_review_that_loses_the_race_at_save_is_already_decided() -> None:
    """The store's conditional write is the last guard; its error reaches the caller."""
    store = LosesTheRaceStore()
    workflow = make_workflow(store=store)
    pending = start_pending(workflow)
    with pytest.raises(AlreadyDecidedError):
        workflow.review(pending.thread_id, accept("222-222"))
    saved = store.get(pending.thread_id)
    assert isinstance(saved, SavedDecision)
    assert saved.reviewer == "rival"
    with pytest.raises(AlreadyDecidedError):  # and the mapping stays decided
        workflow.review(pending.thread_id, accept("222-222"))


# ---- Postgres: checkpointer and store survive a restart ----


@pytest.mark.db
def test_review_after_restart_with_postgres(db: Connection, empty_db_url: str) -> None:
    """Start with one workflow object, review with a new one on the same database."""
    store_connections = partial(connect, empty_db_url)
    with PostgresSaver.from_conn_string(empty_db_url) as saver:
        saver.setup()
        before = make_workflow(checkpointer=saver, store=PostgresDecisionStore(store_connections))
        pending = start_pending(before)

    with PostgresSaver.from_conn_string(empty_db_url) as saver:
        retriever = FakeRetriever()
        after = make_workflow(
            checkpointer=saver,
            store=PostgresDecisionStore(store_connections),
            retrieve=retriever,
        )
        assert after.pending() == [pending]
        saved = after.review(pending.thread_id, accept("222-222"))
        assert after.pending() == []
        with pytest.raises(AlreadyDecidedError):
            after.review(pending.thread_id, accept("222-222"))

    assert (saved.action, saved.cre_ids, saved.reviewer) == ("accept", ["222-222"], "alice")
    assert saved.proposal == pending.proposal
    assert retriever.queries == []  # the new object resumed the paused run, nothing re-ran
    row = db.execute(
        "SELECT status, action, cre_ids, embedding_model, prompt_version FROM mappings "
        "WHERE thread_id = %s",
        (pending.thread_id,),
    ).fetchone()
    assert row == ("decided", "accept", ["222-222"], EMBEDDING_MODEL, PROMPT_VERSION)


@pytest.mark.db
def test_auto_accept_with_postgres(db: Connection, empty_db_url: str) -> None:
    """An auto-accepted mapping is inserted as decided, with no pending step."""
    with PostgresSaver.from_conn_string(empty_db_url) as saver:
        saver.setup()
        workflow = make_workflow(
            threshold=0.8,
            checkpointer=saver,
            store=PostgresDecisionStore(partial(connect, empty_db_url)),
        )
        saved = workflow.start(QUERY)
    assert isinstance(saved, SavedDecision)
    assert (saved.action, saved.reviewer, saved.cre_ids) == ("auto_accept", "auto", ["222-222"])
    row = db.execute(
        "SELECT status, embedding_model, prompt_version FROM mappings WHERE thread_id = %s",
        (saved.thread_id,),
    ).fetchone()
    assert row == ("decided", EMBEDDING_MODEL, PROMPT_VERSION)
