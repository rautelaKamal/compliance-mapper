"""The HTTP API (compliance_mapper/api.py) against an in-memory fake workflow.

No database, no embedding model, no LLM call and no server: FastAPI's TestClient calls the
app in-process. The fake workflow below follows the MappingWorkflow contract
(live_models.py): it keeps proposals in a dict and raises the same three errors.
"""

from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from compliance_mapper import api
from compliance_mapper.api import create_app, parse_args
from compliance_mapper.live_models import (
    MAX_QUERY_CHARS,
    AlreadyDecidedError,
    Candidate,
    InvalidDecisionError,
    LinkedSection,
    MappingProposal,
    PendingReview,
    ReviewDecision,
    SavedDecision,
    TopicDetail,
    UnknownThreadError,
)
from compliance_mapper.live_wiring import LiveServices

NOW = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
QUERY = "All admin logins need an OTP"
PROPOSED = ["111-111", "222-222"]  # the two topics the fake workflow always proposes
OTHER_TOPIC = "333-333"  # exists, but is never proposed: only "correct" may name it

TOPICS = {
    "111-111": TopicDetail(
        cre_id="111-111",
        name="Multi-factor authentication",
        parent_cre_ids=["000-001"],
        linked_sections=[
            LinkedSection(
                standard_name="ASVS",
                section_id="V2.8.1",
                section_text="Verify that time-based OTPs have a defined lifetime.",
                hyperlink="https://example.org/asvs#v2.8.1",
            )
        ],
    ),
    "222-222": TopicDetail(
        cre_id="222-222", name="Session management", parent_cre_ids=[], linked_sections=[]
    ),
    OTHER_TOPIC: TopicDetail(
        cre_id=OTHER_TOPIC, name="Logging", parent_cre_ids=[], linked_sections=[]
    ),
}


def fake_topic_lookup(cre_id: str) -> TopicDetail | None:
    """Return the fake topic with this id, or None, like the real TopicLookup."""
    return TOPICS.get(cre_id)


def fake_candidates() -> list[Candidate]:
    """The candidates the fake verifier returns: one match, one related."""
    return [
        Candidate(
            cre_id=PROPOSED[0], name="MFA", retriever_rank=2, verdict="match", confidence=0.9
        ),
        Candidate(
            cre_id=PROPOSED[1], name="Sessions", retriever_rank=1, verdict="related", confidence=0.4
        ),
    ]


class FakeWorkflow:
    """An in-memory MappingWorkflow: the contract's answers and errors, without any LLM.

    auto_accept=True makes start() decide at once, as the real workflow would once a
    threshold is set, so the API's second response shape can be tested too.
    """

    def __init__(self, auto_accept: bool = False) -> None:
        """Start with no mappings; remember every query start() receives."""
        self.auto_accept = auto_accept
        self.queries: list[str] = []
        self.waiting: dict[str, PendingReview] = {}  # insertion order = oldest first
        self.decided: dict[str, SavedDecision] = {}

    def start(self, query: str) -> PendingReview | SavedDecision:
        """Propose the fixed candidates; queue them for review (or auto-accept the #1)."""
        self.queries.append(query)
        thread_id = f"thread-{len(self.queries)}"
        proposal = MappingProposal(
            query=query,
            candidates=fake_candidates(),
            verifier="fake/verifier",
            verifier_error=None,
            auto_accept_threshold=0.8 if self.auto_accept else None,
            auto_accepted=self.auto_accept,
        )
        if self.auto_accept:
            saved = SavedDecision(
                thread_id=thread_id,
                query=query,
                action="auto_accept",
                cre_ids=[PROPOSED[0]],
                reviewer="auto",
                note=None,
                proposal=proposal,
                decided_at=NOW,
            )
            self.decided[thread_id] = saved
            return saved
        pending = PendingReview(thread_id=thread_id, proposal=proposal, created_at=NOW)
        self.waiting[thread_id] = pending
        return pending

    def pending(self) -> list[PendingReview]:
        """Every mapping still waiting, oldest first."""
        return list(self.waiting.values())

    def review(self, thread_id: str, decision: ReviewDecision) -> SavedDecision:
        """Check the decision against the proposal like the real workflow, then save it."""
        if thread_id in self.decided:
            raise AlreadyDecidedError(f"{thread_id} is decided")
        if thread_id not in self.waiting:
            raise UnknownThreadError(thread_id)
        pending = self.waiting[thread_id]
        proposed = {c.cre_id for c in pending.proposal.candidates}
        if decision.action == "accept" and not set(decision.cre_ids) <= proposed:
            raise InvalidDecisionError("accept names a topic that was not proposed")
        if decision.action == "correct" and not set(decision.cre_ids) <= TOPICS.keys():
            raise InvalidDecisionError("correct names a topic that does not exist")
        saved = SavedDecision(
            thread_id=thread_id,
            query=pending.proposal.query,
            action=decision.action,
            cre_ids=decision.cre_ids,
            reviewer=decision.reviewer,
            note=decision.note,
            proposal=pending.proposal,
            decided_at=NOW,
        )
        del self.waiting[thread_id]
        self.decided[thread_id] = saved
        return saved


class BrokenWorkflow(FakeWorkflow):
    """A workflow whose start() fails unexpectedly, with a secret in the message."""

    def start(self, query: str) -> PendingReview | SavedDecision:
        """Fail the way a lost database connection might."""
        raise RuntimeError("connection to postgresql://mapper:SECRET@db failed")


@pytest.fixture
def workflow() -> FakeWorkflow:
    """A fresh fake workflow with an empty queue."""
    return FakeWorkflow()


@pytest.fixture
def client(workflow: FakeWorkflow) -> TestClient:
    """A test client for the app built around the fake workflow and topic lookup."""
    return TestClient(create_app(workflow, fake_topic_lookup))


def start_one(client: TestClient) -> str:
    """Map QUERY through the API and return the new mapping's thread id."""
    response = client.post("/map", json={"query": QUERY})
    assert response.status_code == 200
    thread_id: str = response.json()["pending"]["thread_id"]
    return thread_id


def test_health(client: TestClient) -> None:
    """GET /health answers ok."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_map_returns_the_pending_review(client: TestClient, workflow: FakeWorkflow) -> None:
    """POST /map wraps the workflow's PendingReview in the pending_review envelope."""
    response = client.post("/map", json={"query": QUERY})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"status", "pending"}
    assert body["status"] == "pending_review"
    pending = PendingReview.model_validate(body["pending"])
    assert pending == workflow.waiting[pending.thread_id]
    assert workflow.queries == [QUERY]


def test_map_strips_spaces_before_calling_the_workflow(
    client: TestClient, workflow: FakeWorkflow
) -> None:
    """Spaces and newlines around the query are removed; the text inside is kept."""
    response = client.post("/map", json={"query": f"  \n{QUERY}\t "})
    assert response.status_code == 200
    assert workflow.queries == [QUERY]


def test_map_returns_the_decision_when_auto_accepted() -> None:
    """If the workflow decides at once (auto-accept), POST /map returns the decided envelope."""
    workflow = FakeWorkflow(auto_accept=True)
    client = TestClient(create_app(workflow, fake_topic_lookup))
    response = client.post("/map", json={"query": QUERY})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"status", "decision"}
    assert body["status"] == "decided"
    decision = SavedDecision.model_validate(body["decision"])
    assert decision == workflow.decided[decision.thread_id]
    assert decision.action == "auto_accept"


@pytest.mark.parametrize(
    "body",
    [{"query": ""}, {"query": "   \n\t"}, {}, {"query": None}, {"query": 42}, {"text": QUERY}],
)
def test_map_rejects_a_missing_or_blank_query(
    client: TestClient, workflow: FakeWorkflow, body: dict[str, Any]
) -> None:
    """A blank, missing or non-text query is a 422, and the workflow is never called."""
    response = client.post("/map", json=body)
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)  # FastAPI's validation error list
    assert workflow.queries == []


def test_map_query_length_limit(client: TestClient, workflow: FakeWorkflow) -> None:
    """A query of exactly MAX_QUERY_CHARS is accepted; one more character is a 422."""
    assert client.post("/map", json={"query": "x" * MAX_QUERY_CHARS}).status_code == 200
    assert client.post("/map", json={"query": "x" * (MAX_QUERY_CHARS + 1)}).status_code == 422
    assert workflow.queries == ["x" * MAX_QUERY_CHARS]


def test_map_rejects_a_huge_body_before_parsing(client: TestClient, workflow: FakeWorkflow) -> None:
    """A body over MAX_BODY_BYTES is refused with 413, whatever it contains."""
    response = client.post("/map", json={"query": "x" * (api.MAX_BODY_BYTES + 1)})
    assert response.status_code == 413
    assert workflow.queries == []


def test_review_queue_lists_pending_mappings_oldest_first(client: TestClient) -> None:
    """GET /review is empty at first, then lists every pending mapping in start order."""
    assert client.get("/review").json() == []
    first, second = start_one(client), start_one(client)
    response = client.get("/review")
    assert response.status_code == 200
    queue = [PendingReview.model_validate(item) for item in response.json()]
    assert [p.thread_id for p in queue] == [first, second]
    assert queue[0].proposal.query == QUERY


@pytest.mark.parametrize(
    "decision",
    [
        {"action": "accept", "cre_ids": [PROPOSED[0]], "reviewer": "rev-1"},
        {"action": "reject", "reviewer": "rev-1", "note": "none of these fits"},
        {"action": "correct", "cre_ids": [OTHER_TOPIC], "reviewer": "rev-1"},
    ],
)
def test_review_saves_the_decision(
    client: TestClient, workflow: FakeWorkflow, decision: dict[str, Any]
) -> None:
    """Accept, reject and correct each return the SavedDecision and empty the queue."""
    thread_id = start_one(client)
    response = client.post(f"/review/{thread_id}", json=decision)
    assert response.status_code == 200
    saved = SavedDecision.model_validate(response.json())
    assert saved == workflow.decided[thread_id]
    assert saved.action == decision["action"]
    assert saved.cre_ids == decision.get("cre_ids", [])
    assert saved.reviewer == "rev-1"
    assert client.get("/review").json() == []


def test_review_of_an_unknown_thread_is_404(client: TestClient) -> None:
    """A thread id the workflow does not know is a 404 with a plain-text detail."""
    response = client.post("/review/no-such-thread", json={"action": "reject", "reviewer": "rev-1"})
    assert response.status_code == 404
    assert response.json() == {"detail": "no mapping with thread id no-such-thread"}


def test_reviewing_twice_is_409(client: TestClient) -> None:
    """A second decision on the same mapping is refused with 409; the first one stays."""
    thread_id = start_one(client)
    decision = {"action": "accept", "cre_ids": [PROPOSED[0]], "reviewer": "rev-1"}
    assert client.post(f"/review/{thread_id}", json=decision).status_code == 200
    response = client.post(f"/review/{thread_id}", json={"action": "reject", "reviewer": "rev-2"})
    assert response.status_code == 409
    assert response.json() == {"detail": f"mapping {thread_id} was already decided"}


@pytest.mark.parametrize(
    ("decision", "reason"),
    [
        (
            {"action": "accept", "cre_ids": [OTHER_TOPIC], "reviewer": "rev-1"},
            "accept names a topic that was not proposed",
        ),
        (
            {"action": "correct", "cre_ids": ["999-999"], "reviewer": "rev-1"},
            "correct names a topic that does not exist",
        ),
    ],
)
def test_a_decision_that_does_not_fit_the_proposal_is_422(
    client: TestClient, workflow: FakeWorkflow, decision: dict[str, Any], reason: str
) -> None:
    """InvalidDecisionError is a 422 whose detail is the workflow's reason, as text."""
    thread_id = start_one(client)
    response = client.post(f"/review/{thread_id}", json=decision)
    assert response.status_code == 422
    assert response.json() == {"detail": reason}
    assert thread_id in workflow.waiting  # still pending: nothing was saved


@pytest.mark.parametrize(
    "decision",
    [
        {"action": "reject", "cre_ids": [PROPOSED[0]], "reviewer": "rev-1"},  # reject with ids
        {"action": "accept", "cre_ids": [], "reviewer": "rev-1"},  # accept with no ids
        {"action": "accept", "reviewer": "rev-1"},  # accept, cre_ids left out
        {"action": "correct", "cre_ids": [], "reviewer": "rev-1"},  # correct with no ids
        {"action": "accept", "cre_ids": [PROPOSED[0]] * 2, "reviewer": "rev-1"},  # duplicates
        {"action": "accept", "cre_ids": [PROPOSED[0]], "reviewer": ""},  # empty reviewer
        {"action": "accept", "cre_ids": [PROPOSED[0]]},  # no reviewer
        {"action": "approve", "cre_ids": [PROPOSED[0]], "reviewer": "rev-1"},  # unknown action
    ],
)
def test_review_validation_failures_are_422(
    client: TestClient, workflow: FakeWorkflow, decision: dict[str, Any]
) -> None:
    """A ReviewDecision that breaks its own rules is a 422 before the workflow is called."""
    thread_id = start_one(client)
    response = client.post(f"/review/{thread_id}", json=decision)
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)  # FastAPI's validation error list
    assert thread_id in workflow.waiting and workflow.decided == {}


def test_topic_detail(client: TestClient) -> None:
    """GET /topics/{cre_id} returns the TopicDetail from the topic lookup."""
    response = client.get("/topics/111-111")
    assert response.status_code == 200
    assert TopicDetail.model_validate(response.json()) == TOPICS["111-111"]


def test_unknown_topic_is_404(client: TestClient) -> None:
    """A topic id the lookup does not know is a 404 with a plain-text detail."""
    response = client.get("/topics/999-999")
    assert response.status_code == 404
    assert response.json() == {"detail": "no topic with id 999-999"}


def test_unexpected_error_is_a_generic_500() -> None:
    """An unexpected workflow error is a 500 with a fixed detail: no message, no traceback."""
    app = create_app(BrokenWorkflow(), fake_topic_lookup)
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post("/map", json={"query": QUERY})
    assert response.status_code == 500
    assert response.json() == {"detail": "internal server error"}
    assert "SECRET" not in response.text and "Traceback" not in response.text


def test_openapi_schema_lists_every_endpoint(client: TestClient) -> None:
    """The OpenAPI schema (behind /docs) builds, with both POST /map answer shapes."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert set(schema["paths"]) == {
        "/health",
        "/map",
        "/review",
        "/review/{thread_id}",
        "/topics/{cre_id}",
    }
    assert {"MapPending", "MapDecided"} <= set(schema["components"]["schemas"])


def test_parse_args_defaults_to_loopback() -> None:
    """With no arguments the API listens on 127.0.0.1:8000; both can be changed."""
    args = parse_args([])
    assert (args.host, args.port) == ("127.0.0.1", 8000)
    args = parse_args(["--host", "0.0.0.0", "--port", "9000"])
    assert (args.host, args.port) == ("0.0.0.0", 9000)


def fake_services(closed: list[bool]) -> LiveServices:
    """LiveServices around the fakes; close() records that it was called."""
    return LiveServices(
        workflow=FakeWorkflow(), topic_lookup=fake_topic_lookup, close=lambda: closed.append(True)
    )


def test_main_serves_the_app_then_closes_the_services(monkeypatch: pytest.MonkeyPatch) -> None:
    """main() serves an app wired to the built services and closes them once it stops."""
    closed: list[bool] = []
    served: list[tuple[str, int]] = []

    def fake_run(app: FastAPI, host: str, port: int) -> None:
        """Stand in for uvicorn.run: check the app works, record where it would listen."""
        assert TestClient(app).get("/topics/111-111").status_code == 200
        assert closed == []  # the services are still open while the server runs
        served.append((host, port))

    monkeypatch.setattr(
        "compliance_mapper.live_wiring.build_live_services", lambda: fake_services(closed)
    )
    monkeypatch.setattr("uvicorn.run", fake_run)
    api.main(["--port", "8123"])
    assert served == [("127.0.0.1", 8123)]
    assert closed == [True]


def test_main_closes_the_services_when_the_server_stops_with_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The services are closed even if the server stops with an exception (e.g. Ctrl+C)."""
    closed: list[bool] = []

    def failing_run(app: FastAPI, host: str, port: int) -> None:
        """Stand in for uvicorn.run: stop the way Ctrl+C does."""
        raise KeyboardInterrupt

    monkeypatch.setattr(
        "compliance_mapper.live_wiring.build_live_services", lambda: fake_services(closed)
    )
    monkeypatch.setattr("uvicorn.run", failing_run)
    with pytest.raises(KeyboardInterrupt):
        api.main([])
    assert closed == [True]
