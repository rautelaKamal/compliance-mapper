"""The HTTP API (compliance_mapper/api.py) against an in-memory fake workflow.

No database, no embedding model, no LLM call and no server: FastAPI's TestClient calls the
app in-process. The fake workflow below follows the MappingWorkflow contract
(live_models.py): it keeps proposals in a dict and raises the same three errors.

The API token is made up (TOKEN). No test reads the repo's real .env: an autouse fixture
points api.read_key at a temporary .env file for every test.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from compliance_mapper import api, env_file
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
TOKEN = "made-up-test-token-0123456789-abcdefghij"  # 40 characters, never a real token
AUTH = {"Authorization": f"Bearer {TOKEN}"}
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


def use_env_file(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    """Make api.read_key read `path` instead of the repo's .env (the real file is never read)."""

    def read_from_path(name: str) -> str:
        """env_file.read_key on the temporary file: same parsing, same errors."""
        return env_file.read_key(name, path)

    monkeypatch.setattr(api, "read_key", read_from_path)


@pytest.fixture(autouse=True)
def env_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary .env holding TOKEN, used by api.read_key in every test of this file."""
    path = tmp_path / ".env"
    path.write_text(f"MAPPER_API_TOKEN={TOKEN}\n", encoding="utf-8")
    use_env_file(monkeypatch, path)
    return path


@pytest.fixture
def workflow() -> FakeWorkflow:
    """A fresh fake workflow with an empty queue."""
    return FakeWorkflow()


@pytest.fixture
def client(workflow: FakeWorkflow) -> TestClient:
    """A test client that sends the right token with every request."""
    return TestClient(create_app(workflow, fake_topic_lookup, TOKEN), headers=AUTH)


@pytest.fixture
def anonymous(workflow: FakeWorkflow) -> TestClient:
    """A test client for the same app that sends no Authorization header by itself."""
    return TestClient(create_app(workflow, fake_topic_lookup, TOKEN))


def start_one(client: TestClient) -> str:
    """Map QUERY through the API and return the new mapping's thread id."""
    response = client.post("/map", json={"query": QUERY})
    assert response.status_code == 200
    thread_id: str = response.json()["pending"]["thread_id"]
    return thread_id


def test_health_needs_no_token(anonymous: TestClient) -> None:
    """GET /health answers ok without any Authorization header (container healthchecks)."""
    response = anonymous.get("/health")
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
    client = TestClient(create_app(workflow, fake_topic_lookup, TOKEN), headers=AUTH)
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
    app = create_app(BrokenWorkflow(), fake_topic_lookup, TOKEN)
    client = TestClient(app, raise_server_exceptions=False, headers=AUTH)
    response = client.post("/map", json={"query": QUERY})
    assert response.status_code == 500
    assert response.json() == {"detail": "internal server error"}
    assert "SECRET" not in response.text and "Traceback" not in response.text


def test_openapi_schema_lists_every_endpoint(anonymous: TestClient) -> None:
    """The OpenAPI schema (behind /docs) builds, with both POST /map answer shapes.

    It needs no token (it describes the code, which is public) and marks every endpoint
    but /health as needing the bearer token, so /docs shows an "Authorize" button.
    """
    response = anonymous.get("/openapi.json")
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
    assert schema["components"]["securitySchemes"]["HTTPBearer"]["scheme"] == "bearer"
    secured = {
        (method.upper(), path)
        for path, operations in schema["paths"].items()
        for method, operation in operations.items()
        if operation.get("security") == [{"HTTPBearer": []}]
    }
    assert secured == {
        ("POST", "/map"),
        ("GET", "/review"),
        ("POST", "/review/{thread_id}"),
        ("GET", "/topics/{cre_id}"),
    }
    assert TOKEN not in response.text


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
        """Stand in for uvicorn.run: check the app works with the .env token and only with it."""
        assert TestClient(app, headers=AUTH).get("/topics/111-111").status_code == 200
        assert TestClient(app).get("/topics/111-111").status_code == 401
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


# ---------------------------------------------------------------- authentication

# Every endpoint that needs the token, with a body the endpoint would accept.
PROTECTED = [
    ("POST", "/map", {"query": QUERY}),
    ("GET", "/review", None),
    ("POST", "/review/thread-1", {"action": "reject", "reviewer": "rev-1"}),
    ("GET", "/topics/111-111", None),
]

# Authorization headers that must all be refused the same way.
REFUSED_HEADERS = {
    "no header": {},
    "wrong token": {"Authorization": "Bearer another-made-up-token-of-forty-chars-xx"},
    "the token plus one character": {"Authorization": f"Bearer {TOKEN}x"},
    "the token minus its last character": {"Authorization": f"Bearer {TOKEN[:-1]}"},
    "Basic scheme": {"Authorization": f"Basic {TOKEN}"},
    "Token scheme": {"Authorization": f"Token {TOKEN}"},
    "no scheme": {"Authorization": TOKEN},
    "Bearer with no token": {"Authorization": "Bearer "},
}


@pytest.mark.parametrize(("method", "path", "body"), PROTECTED)
@pytest.mark.parametrize("headers", REFUSED_HEADERS.values(), ids=list(REFUSED_HEADERS))
def test_protected_endpoints_refuse_a_missing_or_wrong_token(
    anonymous: TestClient,
    workflow: FakeWorkflow,
    method: str,
    path: str,
    body: dict[str, Any] | None,
    headers: dict[str, str],
) -> None:
    """No header, another scheme or a wrong token: 401, one fixed detail, nothing done.

    The answer says a bearer token is needed (WWW-Authenticate: Bearer) and never contains
    the real token, in the body or in any header.
    """
    response = anonymous.request(method, path, json=body, headers=headers)
    assert response.status_code == 401
    assert response.json() == {"detail": "missing or invalid API token"}
    assert response.headers["www-authenticate"] == "Bearer"
    assert TOKEN not in response.text
    assert all(TOKEN not in value for value in response.headers.values())
    assert workflow.queries == [] and workflow.decided == {}  # the workflow never ran


@pytest.mark.parametrize("scheme", ["Bearer", "bearer", "BEARER"])
def test_the_right_token_opens_every_protected_endpoint(
    anonymous: TestClient, workflow: FakeWorkflow, scheme: str
) -> None:
    """With the right token each protected endpoint answers; the scheme name's case is free."""
    headers = {"Authorization": f"{scheme} {TOKEN}"}
    mapped = anonymous.post("/map", json={"query": QUERY}, headers=headers)
    assert mapped.status_code == 200
    thread_id = mapped.json()["pending"]["thread_id"]
    assert anonymous.get("/review", headers=headers).status_code == 200
    decision = {"action": "reject", "reviewer": "rev-1"}
    assert anonymous.post(f"/review/{thread_id}", json=decision, headers=headers).status_code == 200
    assert anonymous.get("/topics/111-111", headers=headers).status_code == 200
    assert workflow.queries == [QUERY] and thread_id in workflow.decided


def test_the_token_is_checked_before_the_body(
    anonymous: TestClient, workflow: FakeWorkflow
) -> None:
    """An invalid decision or query without a token is a 401, not a 422 that describes it."""
    blank_query = anonymous.post("/map", json={"query": ""})
    bad_decision = anonymous.post("/review/thread-1", json={"action": "approve"})
    assert (blank_query.status_code, bad_decision.status_code) == (401, 401)
    assert workflow.queries == []


@pytest.mark.parametrize(
    "bad_token",
    [
        "",
        "x" * 31,  # one character short of api.MIN_TOKEN_CHARS
        "short-secret-value",
        "a" * 20 + " " + "b" * 20,  # a space cannot go into an HTTP header as one word
        "a" * 40 + "\n",  # nor can a line break
        "é" * 40,  # nor a non-ASCII character
    ],
)
def test_create_app_refuses_an_unusable_token(bad_token: str) -> None:
    """An empty, short or unsendable token raises ValueError, and the message never shows it."""
    with pytest.raises(ValueError, match="MAPPER_API_TOKEN") as raised:
        create_app(FakeWorkflow(), fake_topic_lookup, bad_token)
    if bad_token.strip():
        assert bad_token.strip() not in str(raised.value)


def test_create_app_accepts_a_token_of_exactly_the_minimum_length() -> None:
    """A token of exactly MIN_TOKEN_CHARS (32) printable ASCII characters is accepted."""
    token = "t" * api.MIN_TOKEN_CHARS
    client = TestClient(create_app(FakeWorkflow(), fake_topic_lookup, token))
    assert client.get("/review", headers={"Authorization": f"Bearer {token}"}).status_code == 200


def test_token_matches_compares_the_whole_token() -> None:
    """Only the exact token matches; None and non-ASCII input are a plain False."""
    assert api.token_matches(TOKEN, TOKEN)
    assert not api.token_matches(None, TOKEN)
    assert not api.token_matches("", TOKEN)
    assert not api.token_matches(TOKEN[:-1], TOKEN)
    assert not api.token_matches(TOKEN.upper(), TOKEN)
    assert not api.token_matches("é" * len(TOKEN), TOKEN)  # compare_digest would refuse a str


def refuse_to_build(built: list[bool]) -> Callable[[], None]:
    """A build_live_services stand-in that records a call; main() must stop before it."""

    def build() -> None:
        """Record that main() tried to build the services."""
        built.append(True)

    return build


@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0"])
@pytest.mark.parametrize(
    "env_text",
    [
        "GROQ_API_KEY=made-up\n",  # no MAPPER_API_TOKEN line
        "MAPPER_API_TOKEN=\n",  # empty
        "MAPPER_API_TOKEN=too-short-made-up-secret\n",  # under 32 characters
    ],
    ids=["missing", "empty", "too short"],
)
def test_main_refuses_to_start_without_a_usable_token(
    monkeypatch: pytest.MonkeyPatch, env_path: Path, host: str, env_text: str
) -> None:
    """Without a usable token in .env, main() stops before building anything, on any host.

    Loopback is no exception: a Cloudflare tunnel reaches the API from localhost. The
    message names MAPPER_API_TOKEN and how to make one, and never a value from .env.
    """
    env_path.write_text(env_text, encoding="utf-8")
    built: list[bool] = []
    monkeypatch.setattr("compliance_mapper.live_wiring.build_live_services", refuse_to_build(built))
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: pytest.fail("server started"))
    with pytest.raises(SystemExit) as stopped:
        api.main(["--host", host])
    message = str(stopped.value.code)
    assert "MAPPER_API_TOKEN" in message
    assert "secrets.token_urlsafe(32)" in message
    assert "too-short-made-up-secret" not in message and "made-up" not in message
    assert built == []


def test_main_refuses_to_start_without_a_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No .env at all: main() stops with read_key's message plus how to make a token."""
    use_env_file(monkeypatch, tmp_path / "missing" / ".env")
    built: list[bool] = []
    monkeypatch.setattr("compliance_mapper.live_wiring.build_live_services", refuse_to_build(built))
    with pytest.raises(SystemExit) as stopped:
        api.main([])
    message = str(stopped.value.code)
    assert "not found" in message and "MAPPER_API_TOKEN" in message
    assert "secrets.token_urlsafe(32)" in message
    assert built == []


def test_main_reads_the_token_from_the_env_file_not_the_environment(
    monkeypatch: pytest.MonkeyPatch, env_path: Path
) -> None:
    """A MAPPER_API_TOKEN exported in the shell is ignored: only .env counts."""
    env_path.write_text("", encoding="utf-8")
    monkeypatch.setenv("MAPPER_API_TOKEN", TOKEN)
    built: list[bool] = []
    monkeypatch.setattr("compliance_mapper.live_wiring.build_live_services", refuse_to_build(built))
    with pytest.raises(SystemExit, match="MAPPER_API_TOKEN"):
        api.main([])
    assert built == []
