"""Tests for the remote MCP server (compliance_mapper/mcp_remote.py) against a fake HTTP API.

The fake API is a tiny http.server on 127.0.0.1 (port 0: any free port) in a background
thread. It answers with canned JSON and records every request it gets (method, path, body,
Content-Type and Authorization headers). The tools are called through the SDK's in-process
client, like tests/test_mcp_server.py, so the tests see what a real MCP client sees.
Nothing here reaches the internet, loads a model or opens a database.
"""

import asyncio
import json
import logging
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mcp")  # the `api` extra; skip, like the other optional-extra tests

from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, Tool

from compliance_mapper import mcp_remote, mcp_server
from compliance_mapper.live_models import (
    Candidate,
    LinkedSection,
    MappingProposal,
    PendingReview,
    SavedDecision,
    TopicDetail,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CREATED = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
TOKEN = "test-token-123"
# The client's "legacy" mode is the JSON-RPC loop that stdio uses; the error tests use it.
STDIO_MODE = "legacy"

# Final order as the verifier left it; retriever_rank keeps the search order (3, 1, 2).
FINAL_ORDER = [
    Candidate(cre_id="333-333", name="Topic C", retriever_rank=3, verdict="match", confidence=0.9),
    Candidate(
        cre_id="111-111", name="Topic A", retriever_rank=1, verdict="related", confidence=0.6
    ),
    Candidate(
        cre_id="222-222", name="Topic B", retriever_rank=2, verdict="no_match", confidence=0.2
    ),
]

TOPIC = TopicDetail(
    cre_id="111-111",
    name="Topic A",
    parent_cre_ids=["999-999"],
    linked_sections=[
        LinkedSection(
            standard_name="ASVS",
            section_id="V1.2.3",
            section_text="Fake section text.",
            hyperlink="https://example.org/asvs#v1.2.3",
        ),
        LinkedSection(
            standard_name="NIST 800-53 v5",
            section_id="IA-2",
            section_text="Another fake section text.",
            hyperlink=None,
        ),
    ],
)


def make_proposal(threshold: float | None = None) -> MappingProposal:
    """A proposal as the API would send it (auto_accepted only if a threshold is set)."""
    return MappingProposal(
        query="Rule text",
        candidates=FINAL_ORDER,
        verifier="groq/fake-model",
        verifier_error=None,
        auto_accept_threshold=threshold,
        auto_accepted=threshold is not None,
    )


PENDING = PendingReview(thread_id="thread-1", proposal=make_proposal(), created_at=CREATED)
DECISION = SavedDecision(
    thread_id="thread-2",
    query="Rule text",
    action="auto_accept",
    cre_ids=["333-333"],
    reviewer="auto",
    note=None,
    proposal=make_proposal(threshold=0.85),
    decided_at=CREATED,
)


# ---------------------------------------------------------------- the fake API


def json_bytes(data: Any) -> bytes:
    """Encode data as a JSON body."""
    return json.dumps(data).encode("utf-8")


@dataclass
class Canned:
    """One canned answer of the fake API: status, body, extra headers, and a delay."""

    status: int
    body: bytes
    content_type: str = "application/json"
    headers: dict[str, str] = field(default_factory=dict)
    delay: float = 0.0


@dataclass
class Recorded:
    """One request the fake API received."""

    method: str
    path: str
    body: bytes
    content_type: str | None
    authorization: str | None


def ok(data: Any) -> Canned:
    """A 200 answer with a JSON body."""
    return Canned(200, json_bytes(data))


PENDING_ANSWER = ok({"status": "pending_review", "pending": PENDING.model_dump(mode="json")})
DECIDED_ANSWER = ok({"status": "decided", "decision": DECISION.model_dump(mode="json")})
# What the fake API answers for any (method, path) it has no canned answer for.
NOT_FOUND = Canned(404, json_bytes({"detail": "Not Found"}))


class FakeApi(ThreadingHTTPServer):
    """A tiny HTTP API on 127.0.0.1 with canned answers keyed by (method, path)."""

    def __init__(self) -> None:
        """Listen on any free port of 127.0.0.1; no answers and no requests yet."""
        super().__init__(("127.0.0.1", 0), FakeApiHandler)
        self.answers: dict[tuple[str, str], Canned] = {}
        self.requests: list[Recorded] = []

    @property
    def url(self) -> str:
        """The base URL the remote MCP server is pointed at."""
        return f"http://127.0.0.1:{self.server_port}"


class FakeApiHandler(BaseHTTPRequestHandler):
    """Answers every request from the server's canned answers and records it."""

    def do_GET(self) -> None:
        """Answer a GET."""
        self.answer()

    def do_POST(self) -> None:
        """Answer a POST."""
        self.answer()

    def answer(self) -> None:
        """Record the request, wait the canned delay, then send the canned answer."""
        api = self.server
        assert isinstance(api, FakeApi)
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        api.requests.append(
            Recorded(
                method=self.command,
                path=self.path,
                body=body,
                content_type=self.headers.get("Content-Type"),
                authorization=self.headers.get("Authorization"),
            )
        )
        canned = api.answers.get((self.command, self.path), NOT_FOUND)
        time.sleep(canned.delay)
        try:
            self.send_response(canned.status)
            self.send_header("Content-Type", canned.content_type)
            self.send_header("Content-Length", str(len(canned.body)))
            for name, value in canned.headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(canned.body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client gave up waiting (the timeout tests)

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the test output quiet."""


@pytest.fixture
def api() -> Iterator[FakeApi]:
    """Run a fake API in a background thread for one test, then stop it."""
    server = FakeApi()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def closed_port_url() -> str:
    """A 127.0.0.1 URL where nothing listens: the port was free a moment ago."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


# ---------------------------------------------------------------- the MCP client


@pytest.fixture(params=["legacy", "auto"])
def client_mode(request: pytest.FixtureRequest) -> str:
    """Run a client test in both SDK connection modes (as tests/test_mcp_server.py does)."""
    mode: str = request.param
    return mode


def list_tools(server: MCPServer, mode: str) -> dict[str, Tool]:
    """List the server's tools through the SDK's in-process client, keyed by name."""

    async def run() -> dict[str, Tool]:
        """Open a client session and ask for the tool list."""
        async with Client(server, mode=mode) as client:
            listing = await client.list_tools()
        return {tool.name: tool for tool in listing.tools}

    return asyncio.run(run())


def call_tool(
    server: MCPServer, name: str, arguments: dict[str, Any], mode: str = STDIO_MODE
) -> CallToolResult:
    """Call one tool through the SDK's in-process client and return the raw result."""

    async def run() -> CallToolResult:
        """Open a client session and make the call."""
        async with Client(server, mode=mode) as client:
            return await client.call_tool(name, arguments)

    return asyncio.run(run())


def text_of(result: CallToolResult) -> str:
    """The text blocks of a tool result, joined (what a client without structured output reads)."""
    return "\n".join(block.text for block in result.content if isinstance(block, TextContent))


def map_error(api: FakeApi, answer: Canned, **settings: Any) -> str:
    """Make POST /map answer `answer`, call map_control, and return its tool-error text."""
    api.answers[("POST", "/map")] = answer
    server = mcp_remote.create_remote_server(api.url, **settings)
    result = call_tool(server, "map_control", {"text": "Rule text"})
    assert result.is_error
    assert result.structured_content is None
    return text_of(result)


# ---------------------------------------------------------------- the tools


def test_tool_list_is_the_same_as_the_in_process_server(api: FakeApi, client_mode: str) -> None:
    """Same names, titles, descriptions, hints, input and output schemas as mcp_server.py."""
    remote = mcp_remote.create_remote_server(api.url)
    local = mcp_server.create_server(
        mcp_remote.RemoteWorkflow(api.url, None, 1.0), lambda cre_id: None
    )
    remote_tools = list_tools(remote, client_mode)
    assert set(remote_tools) == {"map_control", "get_topic"}
    assert remote_tools == list_tools(local, client_mode)
    assert "UNREVIEWED SUGGESTIONS" in (remote_tools["map_control"].description or "")
    assert api.requests == []  # listing the tools calls nothing


def test_map_control_posts_the_rule_and_returns_unreviewed_suggestions(
    api: FakeApi, client_mode: str
) -> None:
    """The normal case: one POST /map, and the result says plainly who must review, where."""
    api.answers[("POST", "/map")] = PENDING_ANSWER
    server = mcp_remote.create_remote_server(api.url)
    result = call_tool(
        server, "map_control", {"text": "All admin logins need an OTP"}, mode=client_mode
    )
    assert not result.is_error
    [request] = api.requests
    assert (request.method, request.path) == ("POST", "/map")
    assert json.loads(request.body) == {"query": "All admin logins need an OTP"}
    assert request.content_type == "application/json"
    assert request.authorization is None
    data = result.structured_content
    assert data["thread_id"] == "thread-1"
    assert data["status"] == "pending_review"
    assert data["accepted_cre_ids"] == []
    assert data["verifier"] == "groq/fake-model"
    assert data["verifier_error"] is None
    assert data["candidates"] == [c.model_dump(mode="json") for c in FINAL_ORDER]
    # The in-process note, word for word, then where to review on the deployed API.
    assert data["review_note"].startswith(mcp_server.pending_review_note("thread-1"))
    assert f"POST {api.url}/review/thread-1" in data["review_note"]
    assert "UNREVIEWED SUGGESTIONS" in text_of(result)


def test_map_control_note_names_the_review_ui_when_one_is_configured(api: FakeApi) -> None:
    """With a UI URL, the note points a human to the UI as well as to the API."""
    api.answers[("POST", "/map")] = PENDING_ANSWER
    server = mcp_remote.create_remote_server(api.url, ui_url="https://ui.example.org/")
    data = call_tool(server, "map_control", {"text": "Rule text"}).structured_content
    assert "review UI at https://ui.example.org," in data["review_note"]
    assert f"POST {api.url}/review/thread-1" in data["review_note"]


def test_map_control_auto_accepted_says_no_human_reviewed_it(
    api: FakeApi, client_mode: str
) -> None:
    """A "decided" envelope is reported as a machine decision, with the in-process note."""
    api.answers[("POST", "/map")] = DECIDED_ANSWER
    server = mcp_remote.create_remote_server(api.url)
    result = call_tool(server, "map_control", {"text": "Rule text"}, mode=client_mode)
    assert not result.is_error
    data = result.structured_content
    assert data["thread_id"] == "thread-2"
    assert data["status"] == "auto_accepted"
    assert data["accepted_cre_ids"] == ["333-333"]
    assert data["review_note"] == mcp_server.auto_accepted_note(DECISION)


def test_map_control_checks_the_text_before_any_request(api: FakeApi) -> None:
    """Blank or over-long text: the in-process tool errors, and nothing is sent to the API."""
    server = mcp_remote.create_remote_server(api.url)
    blank = call_tool(server, "map_control", {"text": "   "})
    too_long = call_tool(server, "map_control", {"text": "x" * 4001})
    assert blank.is_error and "text is empty" in text_of(blank)
    assert too_long.is_error and "longer than 4000" in text_of(too_long)
    assert api.requests == []


def test_get_topic_returns_the_topic_and_its_linked_sections(
    api: FakeApi, client_mode: str
) -> None:
    """One GET /topics/{cre_id}; the topic comes back whole."""
    api.answers[("GET", "/topics/111-111")] = ok(TOPIC.model_dump(mode="json"))
    server = mcp_remote.create_remote_server(api.url)
    result = call_tool(server, "get_topic", {"cre_id": "111-111"}, mode=client_mode)
    assert not result.is_error
    assert TopicDetail.model_validate(result.structured_content) == TOPIC
    assert [(r.method, r.path, r.body) for r in api.requests] == [("GET", "/topics/111-111", b"")]


def test_get_topic_unknown_id_is_the_in_process_tool_error(api: FakeApi, client_mode: str) -> None:
    """The API's 404 becomes exactly the error the in-process server gives."""
    detail = {"detail": "no topic with id 000-000"}  # the API's own wording (api.py)
    api.answers[("GET", "/topics/000-000")] = Canned(404, json_bytes(detail))
    server = mcp_remote.create_remote_server(api.url)
    result = call_tool(server, "get_topic", {"cre_id": "000-000"}, mode=client_mode)
    assert result.is_error
    assert result.structured_content is None
    assert "No OpenCRE topic with cre_id '000-000'" in text_of(result)


def test_get_topic_404_from_a_wrong_base_url_says_to_check_the_url(api: FakeApi) -> None:
    """A plain "Not Found" 404 is a wrong API URL, not a missing topic."""
    api.answers[("GET", "/topics/111-111")] = NOT_FOUND
    server = mcp_remote.create_remote_server(api.url)
    result = call_tool(server, "get_topic", {"cre_id": "111-111"})
    assert result.is_error
    assert "No OpenCRE topic" not in text_of(result)
    assert "HTTP 404: Not Found" in text_of(result)
    assert mcp_remote.API_URL_ENV in text_of(result)


def test_get_topic_url_encodes_the_id(api: FakeApi) -> None:
    """A slash, space or ? in the id stays inside one path segment of /topics/."""
    server = mcp_remote.create_remote_server(api.url)
    result = call_tool(server, "get_topic", {"cre_id": "a/b c?d"})
    assert result.is_error  # the fake API knows no such topic
    assert [r.path for r in api.requests] == ["/topics/a%2Fb%20c%3Fd"]


# ---------------------------------------------------------------- API errors


def test_a_422_list_detail_becomes_one_readable_line(api: FakeApi) -> None:
    """FastAPI's list of validation errors is shown as "where: message", without the input."""
    detail = [
        {
            "type": "string_too_short",
            "loc": ["body", "query"],
            "msg": "String should have at least 1 character",
            "input": "SECRET-INPUT",
        }
    ]
    text = map_error(api, Canned(422, json_bytes({"detail": detail})))
    assert "HTTP 422: body.query: String should have at least 1 character" in text
    assert "SECRET-INPUT" not in text


def test_a_500_shows_only_its_detail(api: FakeApi) -> None:
    """A server error passes on its detail and nothing else from the body."""
    body = {"detail": "internal server error", "debug": "Traceback SECRET"}
    text = map_error(api, Canned(500, json_bytes(body)))
    assert "failed (HTTP 500: internal server error)" in text
    assert "SECRET" not in text and "Traceback" not in text


def test_a_non_json_error_page_is_not_passed_on(api: FakeApi) -> None:
    """A proxy's HTML error page is replaced by the status name."""
    page = Canned(502, b"<html>SECRET proxy page</html>", content_type="text/html")
    text = map_error(api, page)
    assert "HTTP 502: Bad Gateway" in text
    assert "SECRET" not in text


def test_a_refused_token_error_names_the_variable_not_the_token(api: FakeApi) -> None:
    """A 401 points to COMPLIANCE_MAPPER_API_TOKEN and never shows the token."""
    text = map_error(api, Canned(401, json_bytes({"detail": "invalid token"})), token=TOKEN)
    assert "HTTP 401: invalid token" in text
    assert mcp_remote.API_TOKEN_ENV in text
    assert TOKEN not in text


def test_a_404_on_map_says_to_check_the_api_url(api: FakeApi) -> None:
    """POST /map answered 404 means the URL is not the API's base URL."""
    text = map_error(api, NOT_FOUND)
    assert "HTTP 404: Not Found" in text
    assert mcp_remote.API_URL_ENV in text


def test_a_success_answer_of_the_wrong_shape_is_a_readable_error(api: FakeApi) -> None:
    """Not JSON, an unknown status, or a bad pending review: a tool error, not a crash."""
    for body in (b"<html>hello</html>", json_bytes({"status": "weird"}), json_bytes([1, 2])):
        assert "is not what this MCP server expects" in map_error(api, Canned(200, body))
    bad_pending = json_bytes({"status": "pending_review", "pending": {"thread_id": "t"}})
    assert "is not what this MCP server expects" in map_error(api, Canned(200, bad_pending))


def test_redirects_are_not_followed_so_the_token_goes_nowhere_else(api: FakeApi) -> None:
    """A 301 on GET is an error, not a second request that would carry the token."""
    moved = Canned(301, b"", headers={"Location": f"{api.url}/elsewhere"})
    api.answers[("GET", "/topics/111-111")] = moved
    server = mcp_remote.create_remote_server(api.url, token=TOKEN)
    result = call_tool(server, "get_topic", {"cre_id": "111-111"})
    assert result.is_error
    assert "redirect (HTTP 301: Moved Permanently)" in text_of(result)
    assert [r.path for r in api.requests] == ["/topics/111-111"]


def test_a_slow_map_times_out_and_says_to_check_the_review_queue(api: FakeApi) -> None:
    """POST /map past its time limit: a readable error, and a warning about duplicates."""
    slow = Canned(200, PENDING_ANSWER.body, delay=1.0)
    text = map_error(api, slow, map_timeout=0.2)
    assert f"did not answer POST {api.url}/map within 0.2 seconds" in text
    assert "review queue (GET /review)" in text


def test_a_slow_topic_lookup_times_out_with_a_readable_error(api: FakeApi) -> None:
    """GET /topics past its own, shorter time limit: a readable error."""
    api.answers[("GET", "/topics/111-111")] = Canned(200, b"{}", delay=1.0)
    server = mcp_remote.create_remote_server(api.url, topic_timeout=0.2)
    result = call_tool(server, "get_topic", {"cre_id": "111-111"})
    assert result.is_error
    assert f"did not answer GET {api.url}/topics/111-111 within 0.2 seconds" in text_of(result)
    assert "review queue" not in text_of(result)


def test_a_refused_connection_is_a_readable_error() -> None:
    """Nothing listening at the URL: the tool says so instead of crashing."""
    url = closed_port_url()
    server = mcp_remote.create_remote_server(url)
    result = call_tool(server, "get_topic", {"cre_id": "111-111"})
    assert result.is_error
    assert f"Could not reach the compliance-mapper API for GET {url}/topics/111-111" in (
        text_of(result)
    )
    assert "connection refused" in text_of(result)


def test_the_token_is_sent_only_when_set(api: FakeApi) -> None:
    """No token: no Authorization header. A token: "Bearer <token>"."""
    api.answers[("GET", "/topics/111-111")] = ok(TOPIC.model_dump(mode="json"))
    for token in (None, TOKEN):
        server = mcp_remote.create_remote_server(api.url, token=token)
        assert not call_tool(server, "get_topic", {"cre_id": "111-111"}).is_error
    assert [r.authorization for r in api.requests] == [None, f"Bearer {TOKEN}"]


# ---------------------------------------------------------------- pure helpers


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b'{"detail": "no topic with id 1"}', "no topic with id 1"),
        (b'{"detail": [{"loc": ["body", "query"], "msg": "bad"}, {"x": 1}]}', "body.query: bad"),
        (b'{"detail": ""}', None),
        (b'{"other": "x"}', None),
        (b"[1, 2]", None),
        (b"Content Too Large", None),
        (b"\xff\xfe", None),
    ],
)
def test_error_detail_reads_only_the_detail(body: bytes, expected: str | None) -> None:
    """The detail as text (a 422 list joined), or None when the body has none."""
    detail = mcp_remote.error_detail(body)
    if expected is None:
        assert detail is None
    else:
        assert detail is not None and detail.startswith(expected)


def test_error_detail_is_cut_to_a_readable_length() -> None:
    """A huge detail is shortened, so one error cannot flood the client."""
    detail = mcp_remote.error_detail(json_bytes({"detail": "x" * 10_000}))
    assert detail is not None
    assert len(detail) == mcp_remote.MAX_DETAIL_CHARS + len("...")


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://my-space.hf.space/", "https://my-space.hf.space"),
        ("https://api.example.org/base/", "https://api.example.org/base"),
        ("http://localhost:8000", "http://localhost:8000"),
        ("http://127.0.0.1:8000/", "http://127.0.0.1:8000"),
        ("http://[::1]:8000", "http://[::1]:8000"),
    ],
)
def test_check_base_url_accepts_https_and_local_http(url: str, expected: str) -> None:
    """https anywhere, plain http only for localhost; the trailing slash is dropped."""
    assert mcp_remote.check_base_url(url, "API URL") == expected


@pytest.mark.parametrize(
    "url",
    [
        "http://api.example.org",
        "ftp://api.example.org",
        "api.example.org",
        "https://",
        "",
        "https://user:hunter2@api.example.org",
        "https://api.example.org/?x=1",
        "https://api.example.org/#top",
        "https://api.example.org:99999",
        "https://api.example.org/a b",
        "https://api.example.org/\n",
    ],
)
def test_check_base_url_refuses_everything_else(url: str) -> None:
    """Plain http to another host, other schemes, credentials, queries, bad ports, spaces."""
    with pytest.raises(ValueError) as error:
        mcp_remote.check_base_url(url, "API URL")
    assert "hunter2" not in str(error.value)
    with pytest.raises(ValueError):
        mcp_remote.create_remote_server(url)


def test_settings_flag_wins_over_the_environment() -> None:
    """--api-url beats COMPLIANCE_MAPPER_API_URL; a blank flag falls back to the variable."""
    assert mcp_remote.resolve_api_url("https://a.example.org", "https://b.example.org") == (
        "https://a.example.org"
    )
    assert mcp_remote.resolve_api_url("  ", "https://b.example.org/") == "https://b.example.org"
    assert mcp_remote.resolve_ui_url(None, None) is None
    assert mcp_remote.resolve_ui_url(None, "https://ui.example.org") == "https://ui.example.org"
    with pytest.raises(ValueError, match=mcp_remote.API_URL_ENV):
        mcp_remote.resolve_api_url(None, " ")


@pytest.mark.parametrize("bad_token", ["two words", "line\nbreak", "tökén"])
def test_resolve_token_refuses_a_token_that_cannot_be_a_header(bad_token: str) -> None:
    """A token must fit in an HTTP header; the error never repeats the token."""
    with pytest.raises(ValueError) as error:
        mcp_remote.resolve_token(bad_token)
    assert bad_token not in str(error.value)


def test_resolve_token_unset_or_blank_is_no_token() -> None:
    """No variable, or a blank one, means no Authorization header."""
    assert mcp_remote.resolve_token(None) is None
    assert mcp_remote.resolve_token("   ") is None
    assert mcp_remote.resolve_token(f" {TOKEN} ") == TOKEN


# ---------------------------------------------------------------- imports and main()


HEAVY_MODULES = (
    "compliance_mapper.live_wiring",
    "compliance_mapper.live",
    "compliance_mapper.workflow",
    "compliance_mapper.db",
    "sentence_transformers",
    "torch",
    "psycopg",
)


def test_importing_the_module_loads_no_model_database_or_live_wiring() -> None:
    """In a fresh interpreter, importing mcp_remote pulls in none of the heavy modules."""
    code = (
        "import json, sys\n"
        "import compliance_mapper.mcp_remote\n"
        f"print(json.dumps([m for m in {HEAVY_MODULES!r} if m in sys.modules]))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
        timeout=60,
    )
    assert json.loads(done.stdout) == []


def test_the_module_over_real_stdio_writes_only_mcp_messages_to_stdout(
    api: FakeApi, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """End to end: `python -m compliance_mapper.mcp_remote` as a subprocess, as a client runs it.

    Settings come from the environment. The SDK's stdio client logs an error for every
    stdout line that is not an MCP message ("Failed to parse JSONRPC message from server"),
    so there must be none. The token goes to the API in the header, never to stderr.
    """
    api.answers[("POST", "/map")] = PENDING_ANSWER
    api.answers[("GET", "/topics/111-111")] = ok(TOPIC.model_dump(mode="json"))
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "compliance_mapper.mcp_remote"],
        env={mcp_remote.API_URL_ENV: api.url, mcp_remote.API_TOKEN_ENV: TOKEN},
        cwd=REPO_ROOT,
    )

    async def run(errlog: Any) -> tuple[CallToolResult, CallToolResult]:
        """Start the subprocess, call both tools, and stop it."""
        async with Client(stdio_client(params, errlog=errlog), mode=STDIO_MODE) as client:
            mapped = await client.call_tool("map_control", {"text": "Rule text"})
            topic = await client.call_tool("get_topic", {"cre_id": "111-111"})
        return mapped, topic

    stderr_path = tmp_path / "stderr.txt"
    with caplog.at_level(logging.WARNING, logger="mcp"), stderr_path.open("w") as errlog:
        mapped, topic = asyncio.run(run(errlog))
    assert [r.getMessage() for r in caplog.records if r.name.startswith("mcp.client")] == []
    assert not mapped.is_error and mapped.structured_content["thread_id"] == "thread-1"
    assert TopicDetail.model_validate(topic.structured_content) == TOPIC
    assert [r.authorization for r in api.requests] == [f"Bearer {TOKEN}"] * 2
    stderr = stderr_path.read_text()
    assert f"API {api.url}, token set" in stderr
    assert TOKEN not in stderr


def record_main(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Run main(argv) with the stdio loop faked; return the server settings and transports."""
    built: list[dict[str, Any]] = []
    served: list[str] = []
    original = mcp_remote.create_remote_server

    def recording_create(api_url: str, **settings: Any) -> MCPServer:
        """Record the settings main() passes, then build the real server."""
        built.append({"api_url": api_url, **settings})
        return original(api_url, **settings)

    def fake_run(self: MCPServer, transport: str = "stdio") -> None:
        """Stand in for the stdio loop: record the transport."""
        served.append(transport)

    monkeypatch.setattr(mcp_remote, "create_remote_server", recording_create)
    monkeypatch.setattr(MCPServer, "run", fake_run)
    mcp_remote.main(argv)
    return built, served


def test_main_serves_over_stdio_with_settings_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """URL and token from the environment; stdout stays empty; the token is never printed."""
    monkeypatch.setenv(mcp_remote.API_URL_ENV, "https://api.example.invalid/")
    monkeypatch.setenv(mcp_remote.API_TOKEN_ENV, TOKEN)
    monkeypatch.delenv(mcp_remote.UI_URL_ENV, raising=False)
    built, served = record_main(monkeypatch, [])
    assert built == [
        {
            "api_url": "https://api.example.invalid",
            "token": TOKEN,
            "ui_url": None,
            "map_timeout": mcp_remote.MAP_TIMEOUT_SECONDS,
            "topic_timeout": mcp_remote.TOPIC_TIMEOUT_SECONDS,
        }
    ]
    assert served == ["stdio"]
    output = capsys.readouterr()
    assert output.out == ""
    assert "https://api.example.invalid" in output.err and "token set" in output.err
    assert TOKEN not in output.err


def test_main_flags_win_over_the_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--api-url, --ui-url and the time limits from the command line are used."""
    monkeypatch.setenv(mcp_remote.API_URL_ENV, "https://env.example.invalid")
    monkeypatch.delenv(mcp_remote.API_TOKEN_ENV, raising=False)
    argv = [
        "--api-url",
        "https://flag.example.invalid",
        "--ui-url",
        "https://ui.example.invalid",
        "--map-timeout",
        "300",
        "--topic-timeout",
        "5",
    ]
    built, _ = record_main(monkeypatch, argv)
    assert built == [
        {
            "api_url": "https://flag.example.invalid",
            "token": None,
            "ui_url": "https://ui.example.invalid",
            "map_timeout": 300.0,
            "topic_timeout": 5.0,
        }
    ]
    assert "token not set" in capsys.readouterr().err


def test_main_without_an_api_url_stops_with_a_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No URL anywhere: the process stops with a message naming the variable, nothing served."""
    monkeypatch.delenv(mcp_remote.API_URL_ENV, raising=False)
    with pytest.raises(SystemExit) as stopped:
        record_main(monkeypatch, [])
    assert mcp_remote.API_URL_ENV in str(stopped.value.code)
    assert capsys.readouterr().out == ""


def test_main_refuses_a_time_limit_of_zero(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A time limit must be above zero; argparse stops with its usage error on stderr."""
    with pytest.raises(SystemExit) as stopped:
        record_main(monkeypatch, ["--api-url", "https://api.example.invalid", "--map-timeout", "0"])
    assert stopped.value.code == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "must be above 0 seconds" in output.err
