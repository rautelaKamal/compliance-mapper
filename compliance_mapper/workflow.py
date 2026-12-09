"""The live mapping workflow (week 3) as a LangGraph graph with a human-review pause.

One mapping is one LangGraph "thread" (a run with its own saved state):

    retrieve -> verify -+-> auto_accept ---------------------------> save
                        +-> queue_for_review -> human_review -------> save

- retrieve: the injected RetrieveFn proposes the top topics for the query;
- verify: the injected VerifyFn judges them; the MappingProposal is built here, with
  auto_accepted from step 5's threshold rule (verifier.is_auto_accepted), and the
  embedding model and prompt version this workflow was built with (every proposal says
  which configuration made it);
- auto_accept: only when a threshold is set, the verifier did not say none_fit, and the
  top candidate is a confident "match". config.LIVE_AUTO_ACCEPT_THRESHOLD is None, so
  this never happens yet;
- queue_for_review: writes the pending row the reviewers see (DecisionStore.add_pending);
- human_review: calls LangGraph's interrupt(), which stops the run and saves its state in
  the checkpointer. review() later resumes the thread with Command(resume=decision);
- save: writes the decision through the DecisionStore.

The graph state holds plain JSON-friendly dicts (model_dump(mode="json")), not Pydantic
objects, so any checkpointer can save it without knowing our classes.

Every decision is checked BEFORE the paused run is resumed. That matters: once a resume
value reaches a paused node, LangGraph keeps it for that node even if the node then fails
(checked against langgraph 1.2.25), so a refused decision must never get that far.
"""

import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal, TypedDict

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

from compliance_mapper.decisions import DecisionStore
from compliance_mapper.live_models import (
    AlreadyDecidedError,
    Candidate,
    InvalidDecisionError,
    MappingProposal,
    PendingReview,
    RetrieveFn,
    ReviewDecision,
    SavedDecision,
    UnknownThreadError,
    VerifyFn,
)
from compliance_mapper.verifier import is_auto_accepted

AUTO_REVIEWER = "auto"  # the reviewer name on an auto-accepted decision (docs/CONTRACTS.md 7)

TopicExistsFn = Callable[[str], bool]


class MappingState(TypedDict, total=False):
    """What the graph carries from node to node for one mapping (JSON-friendly only).

    total=False: each node adds its keys, so early in a run the later keys are missing.
    """

    thread_id: str
    query: str
    candidates: list[dict[str, Any]]  # Candidate dumps, retriever order
    proposal: dict[str, Any]  # MappingProposal dump
    decision: dict[str, Any]  # ReviewDecision dump, or the auto-accept decision


def top_is_auto_accepted(
    candidates: list[Candidate], none_fit: bool | None, threshold: float | None
) -> bool:
    """True if the #1 candidate may be accepted without a human.

    No threshold means never. Otherwise step 5's rule (verifier.is_auto_accepted): none_fit
    is not true AND verdict "match" AND confidence >= threshold. A candidate without a
    verdict or a confidence (the verifier gave no usable answer) is never auto-accepted.
    """
    if threshold is None or not candidates:
        return False
    top = candidates[0]
    if top.verdict is None or top.confidence is None:
        return False
    judgement = {"verdict": top.verdict, "confidence": top.confidence}
    return is_auto_accepted(judgement, none_fit, threshold)


def build_proposal(
    query: str,
    candidates: list[Candidate],
    verifier: str | None,
    verifier_error: str | None,
    none_fit: bool | None,
    threshold: float | None,
    embedding_model: str,
    prompt_version: str,
) -> MappingProposal:
    """Put the verified candidates, none_fit and the auto-accept outcome into one proposal.

    embedding_model and prompt_version record which configuration made it (the live index's
    model name and the verifier's prompt version), so a saved decision can be traced to it.
    """
    return MappingProposal(
        query=query,
        candidates=candidates,
        verifier=verifier,
        verifier_error=verifier_error,
        none_fit=none_fit,
        auto_accept_threshold=threshold,
        auto_accepted=top_is_auto_accepted(candidates, none_fit, threshold),
        embedding_model=embedding_model,
        prompt_version=prompt_version,
    )


def check_decision(
    proposal: MappingProposal, decision: ReviewDecision, topic_exists: TopicExistsFn
) -> None:
    """Raise InvalidDecisionError if the decision does not fit the proposal.

    ReviewDecision itself already checks the shape (reject has no ids, accept and correct
    have some, no duplicates). Here: accept may only confirm proposed topics; correct may
    name any topic, but it must exist. reject needs no check.
    """
    if decision.action == "accept":
        proposed = {candidate.cre_id for candidate in proposal.candidates}
        not_proposed = [cre_id for cre_id in decision.cre_ids if cre_id not in proposed]
        if not_proposed:
            raise InvalidDecisionError(
                f"accept names topics that were not proposed: {not_proposed}"
            )
    if decision.action == "correct":
        unknown = [cre_id for cre_id in decision.cre_ids if not topic_exists(cre_id)]
        if unknown:
            raise InvalidDecisionError(f"correct names topics that do not exist: {unknown}")


def auto_accept_decision(proposal: MappingProposal) -> dict[str, Any]:
    """The decision recorded when the top candidate is auto-accepted: that one topic."""
    return {
        "action": "auto_accept",
        "cre_ids": [proposal.candidates[0].cre_id],
        "reviewer": AUTO_REVIEWER,
        "note": None,
    }


def route_after_verify(state: MappingState) -> Literal["auto_accept", "queue_for_review"]:
    """Send an auto-accepted proposal straight to saving, everything else to a human."""
    if state["proposal"]["auto_accepted"]:
        return "auto_accept"
    return "queue_for_review"


class LangGraphWorkflow:
    """MappingWorkflow (compliance_mapper/live_models.py) built on a LangGraph graph.

    Everything it needs is passed in, so tests use fakes: retrieve and verify functions,
    the auto-accept threshold (None: always ask a human), a check that a topic id exists
    (for "correct"), the LangGraph checkpointer (in memory for tests, PostgresSaver live),
    the decision store, the embedding model and prompt version written into every
    proposal (no defaults: each workflow must say what it runs), and callbacks (e.g. the
    LangSmith tracer) for every graph run.
    """

    def __init__(
        self,
        retrieve: RetrieveFn,
        verify: VerifyFn,
        threshold: float | None,
        topic_exists: TopicExistsFn,
        checkpointer: BaseCheckpointSaver[Any],
        store: DecisionStore,
        embedding_model: str,
        prompt_version: str,
        callbacks: list[BaseCallbackHandler] | None = None,
    ) -> None:
        """Keep the parts and compile the graph once; every mapping reuses it."""
        self._retrieve_fn = retrieve
        self._verify_fn = verify
        self._threshold = threshold
        self._embedding_model = embedding_model
        self._prompt_version = prompt_version
        self._topic_exists = topic_exists
        self._store = store
        self._callbacks = list(callbacks or [])
        self._graph = self._build_graph(checkpointer)

    def _build_graph(
        self, checkpointer: BaseCheckpointSaver[Any]
    ) -> CompiledStateGraph[MappingState, None, MappingState, MappingState]:
        """Wire the nodes and edges (the picture in the module docstring) and compile."""
        graph = StateGraph(MappingState)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("verify", self._verify)
        graph.add_node("auto_accept", self._auto_accept)
        graph.add_node("queue_for_review", self._queue_for_review)
        graph.add_node("human_review", self._human_review)
        graph.add_node("save", self._save)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "verify")
        graph.add_conditional_edges(
            "verify", route_after_verify, ["auto_accept", "queue_for_review"]
        )
        graph.add_edge("auto_accept", "save")
        graph.add_edge("queue_for_review", "human_review")
        graph.add_edge("human_review", "save")
        graph.add_edge("save", END)
        return graph.compile(checkpointer=checkpointer)

    # ---- graph nodes: each reads the state and returns only the keys it adds ----

    def _retrieve(self, state: MappingState) -> MappingState:
        """Node: ask the retriever for the candidate topics of the query."""
        candidates = self._retrieve_fn(state["query"])
        return {"candidates": [candidate.model_dump(mode="json") for candidate in candidates]}

    def _verify(self, state: MappingState) -> MappingState:
        """Node: let the verifier judge the candidates and build the proposal."""
        candidates = [Candidate.model_validate(c) for c in state["candidates"]]
        result = self._verify_fn(state["query"], candidates)
        proposal = build_proposal(
            state["query"],
            result.candidates,
            result.verifier,
            result.verifier_error,
            result.none_fit,
            self._threshold,
            self._embedding_model,
            self._prompt_version,
        )
        return {"proposal": proposal.model_dump(mode="json")}

    def _auto_accept(self, state: MappingState) -> MappingState:
        """Node: record the auto-accept decision (top candidate, reviewer "auto")."""
        proposal = MappingProposal.model_validate(state["proposal"])
        return {"decision": auto_accept_decision(proposal)}

    def _queue_for_review(self, state: MappingState) -> MappingState:
        """Node: put the proposal in the review queue.

        A node of its own, not part of human_review, because LangGraph runs the paused
        node again from its first line when it resumes; the queue write must not run twice.
        """
        proposal = MappingProposal.model_validate(state["proposal"])
        self._store.add_pending(state["thread_id"], proposal)
        return {}

    def _human_review(self, state: MappingState) -> MappingState:
        """Node: pause until a reviewer decides, then hand the decision on.

        The first time, interrupt() stops the run (the checkpointer saves where it
        stopped). review() resumes the thread with Command(resume=decision); LangGraph runs
        this node again and interrupt() now returns that decision instead of stopping.
        """
        decision = interrupt({"thread_id": state["thread_id"], "proposal": state["proposal"]})
        return {"decision": decision}

    def _save(self, state: MappingState) -> MappingState:
        """Node: write the final decision through the store (it refuses a second one)."""
        decision = state["decision"]
        saved = SavedDecision(
            thread_id=state["thread_id"],
            query=state["query"],
            action=decision["action"],
            cre_ids=decision["cre_ids"],
            reviewer=decision["reviewer"],
            note=decision["note"],
            proposal=MappingProposal.model_validate(state["proposal"]),
            decided_at=datetime.now(UTC),
        )
        self._store.save_decision(saved)
        return {}

    # ---- MappingWorkflow ----

    def _config(self, thread_id: str) -> RunnableConfig:
        """The run config: which thread, and the callbacks (tracing) for this run."""
        return {"configurable": {"thread_id": thread_id}, "callbacks": list(self._callbacks)}

    def _stored(self, thread_id: str) -> PendingReview | SavedDecision:
        """Read the mapping back from the store after a run; it must be there."""
        found = self._store.get(thread_id)
        if found is None:
            raise RuntimeError(f"the workflow run {thread_id} ended without a stored mapping")
        return found

    def start(self, query: str) -> PendingReview | SavedDecision:
        """Map one query: run the graph until it pauses for a human or saves a decision.

        A new random thread id per mapping. durability="sync" makes LangGraph save each
        step before starting the next, so a paused run is on disk when start() returns.
        Spaces and blank lines around the query are removed first: the keyword search
        reads the query's first line, and a leading newline would leave it empty.
        """
        thread_id = str(uuid.uuid4())
        self._graph.invoke(
            {"thread_id": thread_id, "query": query.strip()},
            self._config(thread_id),
            durability="sync",
        )
        return self._stored(thread_id)

    def pending(self) -> list[PendingReview]:
        """Every mapping still waiting for a human, oldest first (from the store)."""
        return self._store.pending()

    def _is_paused(self, config: RunnableConfig) -> bool:
        """True if the run is paused at human_review, waiting for a decision."""
        return bool(self._graph.get_state(config).interrupts)

    def _save_directly(self, current: PendingReview, decision: ReviewDecision) -> None:
        """Save an already-checked decision straight to the store, without the graph.

        Used when the store says "pending" but the run is not paused at human_review: an
        earlier save or checkpoint write failed half-way (the pause is then used up), or
        start() failed after queueing the mapping. The store is the record of truth (it
        is what reviewers see), so the decision goes there; the store still refuses a
        second decision (AlreadyDecidedError). Without this, such a mapping would stay in
        the queue for good and every review of it would fail (cold review, 2026-12-03).
        """
        self._store.save_decision(
            SavedDecision(
                thread_id=current.thread_id,
                query=current.proposal.query,
                action=decision.action,
                cre_ids=decision.cre_ids,
                reviewer=decision.reviewer,
                note=decision.note,
                proposal=current.proposal,
                decided_at=datetime.now(UTC),
            )
        )

    def review(self, thread_id: str, decision: ReviewDecision) -> SavedDecision:
        """Check the decision, resume the paused run with it, return what was saved.

        All checks run before the resume, so a refused decision leaves the run paused and
        a valid decision can still be given afterwards. If the run is not paused (see
        _save_directly), the decision is saved straight to the store instead. If two
        reviews of one mapping race, the store's write accepts only the first; the second
        gets AlreadyDecidedError (raised in the save node, it comes out of invoke unchanged).
        """
        current = self._store.get(thread_id)
        if current is None:
            raise UnknownThreadError(thread_id)
        if isinstance(current, SavedDecision):
            raise AlreadyDecidedError(f"mapping {thread_id} was already decided ({current.action})")
        check_decision(current.proposal, decision, self._topic_exists)
        config = self._config(thread_id)
        if self._is_paused(config):
            self._graph.invoke(
                Command(resume=decision.model_dump(mode="json")), config, durability="sync"
            )
        else:
            self._save_directly(current, decision)
        saved = self._stored(thread_id)
        if not isinstance(saved, SavedDecision):
            raise RuntimeError(f"mapping {thread_id} is still pending after its review")
        return saved
