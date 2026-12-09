"""Tests for the MCP server (compliance_mapper/mcp_server.py) with a fake workflow and lookup.

Every tool call goes through the SDK's own in-process client (mcp.Client), so the tests see
what a real MCP client sees: the tool list, structured output, the JSON text, tool errors.
No database, no embedding model, no LLM call.
"""

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest

pytest.importorskip("mcp")  # the `api` extra; skip, like the other optional-extra tests

from mcp import Client
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, Tool

from compliance_mapper import live_wiring, mcp_server
from compliance_mapper.live_models import (
    Candidate,
    LinkedSection,
    MappingProposal,
    PendingReview,
    ReviewDecision,
    SavedDecision,
    TopicDetail,
)

CREATED = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)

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


def make_proposal(
    query: str,
    candidates: list[Candidate],
    verifier: str | None = "groq/fake-model",
    verifier_error: str | None = None,
    threshold: float | None = None,
    none_fit: bool | None = False,
) -> MappingProposal:
    """A proposal as the workflow would build it (auto_accepted only if a threshold is set)."""
    return MappingProposal(
        query=query,
        candidates=candidates,
        verifier=verifier,
        verifier_error=verifier_error,
        none_fit=none_fit,
        auto_accept_threshold=threshold,
        auto_accepted=threshold is not None,
        embedding_model="step6-seed1",
        prompt_version="v4",
    )


def pending_review(proposal: MappingProposal) -> PendingReview:
    """A mapping waiting for a human, the normal outcome of start()."""
    return PendingReview(thread_id="thread-1", proposal=proposal, created_at=CREATED)


def auto_decision(action: str = "auto_accept") -> SavedDecision:
    """A decision as start() returns it when it auto-accepts (action is settable for bugs)."""
    proposal = make_proposal("Rule text", FINAL_ORDER, threshold=0.85)
    return SavedDecision.model_validate(
        {
            "thread_id": "thread-2",
            "query": "Rule text",
            "action": action,
            "cre_ids": ["333-333"],
            "reviewer": "auto",
            "note": None,
            "proposal": proposal,
            "decided_at": CREATED,
        }
    )


class FakeWorkflow:
    """A MappingWorkflow that returns a fixed outcome and remembers the queries it got."""

    def __init__(self, outcome: PendingReview | SavedDecision) -> None:
        """Remember the outcome every start() returns."""
        self.outcome = outcome
        self.queries: list[str] = []

    def start(self, query: str) -> PendingReview | SavedDecision:
        """Record the query and return the fixed outcome."""
        self.queries.append(query)
        return self.outcome

    def pending(self) -> list[PendingReview]:
        """Not used by the MCP server."""
        return []

    def review(self, thread_id: str, decision: ReviewDecision) -> SavedDecision:
        """The MCP server never reviews; reviewing goes through the HTTP API."""
        raise AssertionError("the MCP server must not review")


def fake_topic_lookup(cre_id: str) -> TopicDetail | None:
    """Know exactly one topic, TOPIC; every other id does not exist."""
    return TOPIC if cre_id == TOPIC.cre_id else None


def pending_workflow() -> FakeWorkflow:
    """A workflow whose mapping waits for review, with the verifier's final order."""
    return FakeWorkflow(pending_review(make_proposal("Rule text", FINAL_ORDER)))


@pytest.fixture(params=["legacy", "auto"])
def client_mode(request: pytest.FixtureRequest) -> str:
    """Run each client test in both SDK connection modes.

    "legacy": the initialize handshake over JSON-RPC message streams (the server loop that
    stdio uses); "auto": the SDK's newer direct in-process path.
    """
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


def call_tool(server: MCPServer, mode: str, name: str, arguments: dict[str, Any]) -> CallToolResult:
    """Call one tool through the SDK's in-process client and return the raw result."""

    async def run() -> CallToolResult:
        """Open a client session and make the call."""
        async with Client(server, mode=mode) as client:
            return await client.call_tool(name, arguments)

    return asyncio.run(run())


def text_of(result: CallToolResult) -> str:
    """The text blocks of a tool result, joined (what a client without structured output reads)."""
    return "\n".join(block.text for block in result.content if isinstance(block, TextContent))


def test_lists_both_tools_and_their_descriptions_carry_the_review_caveat(client_mode: str) -> None:
    """An LLM client learns from the tool list alone that suggestions need a human review."""
    server = mcp_server.create_server(pending_workflow(), fake_topic_lookup)
    tools = list_tools(server, client_mode)
    assert set(tools) == {"map_control", "get_topic"}
    map_description = tools["map_control"].description or ""
    assert "UNREVIEWED SUGGESTIONS" in map_description
    assert "POST /review/{thread_id}" in map_description
    assert "review" in (tools["get_topic"].description or "")
    assert list(tools["map_control"].input_schema["properties"]) == ["text"]
    assert list(tools["get_topic"].input_schema["properties"]) == ["cre_id"]
    map_hints = tools["map_control"].annotations
    topic_hints = tools["get_topic"].annotations
    assert map_hints is not None and map_hints.read_only_hint is False
    assert topic_hints is not None and topic_hints.read_only_hint is True


def test_map_control_returns_unreviewed_suggestions_in_final_order(client_mode: str) -> None:
    """The normal case: the mapping waits for a human, and the result says so plainly."""
    workflow = pending_workflow()
    server = mcp_server.create_server(workflow, fake_topic_lookup)
    result = call_tool(server, client_mode, "map_control", {"text": "All admin logins need an OTP"})
    assert not result.is_error
    assert workflow.queries == ["All admin logins need an OTP"]
    data = result.structured_content
    assert data["thread_id"] == "thread-1"
    assert data["status"] == "pending_review"
    assert data["accepted_cre_ids"] == []
    assert data["verifier"] == "groq/fake-model"
    assert data["verifier_error"] is None
    assert data["none_fit"] is False
    assert (data["embedding_model"], data["prompt_version"]) == ("step6-seed1", "v4")
    assert "NONE of these topics fits" not in data["review_note"]
    # The verifier's final order, each with its verdict, confidence and search rank.
    assert data["candidates"] == [c.model_dump(mode="json") for c in FINAL_ORDER]
    assert "UNREVIEWED SUGGESTIONS" in data["review_note"]
    assert "POST /review/thread-1" in data["review_note"]
    # A client that reads only the text block sees the same warning.
    assert "UNREVIEWED SUGGESTIONS" in text_of(result)


def test_map_control_reports_the_verifier_error_when_no_llm_answered(client_mode: str) -> None:
    """With no usable LLM answer the candidates keep search order and the error is shown."""
    in_search_order = [FINAL_ORDER[1], FINAL_ORDER[2], FINAL_ORDER[0]]  # ranks 1, 2, 3
    unjudged = [c.model_copy(update={"verdict": None, "confidence": None}) for c in in_search_order]
    proposal = make_proposal(
        "Rule text", unjudged, verifier=None, verifier_error="timeout", none_fit=None
    )
    server = mcp_server.create_server(FakeWorkflow(pending_review(proposal)), fake_topic_lookup)
    data = call_tool(server, client_mode, "map_control", {"text": "Rule text"}).structured_content
    assert data["verifier"] is None
    assert data["verifier_error"] == "timeout"
    assert data["none_fit"] is None
    assert [c["cre_id"] for c in data["candidates"]] == ["111-111", "222-222", "333-333"]
    assert all(c["verdict"] is None for c in data["candidates"])
    assert data["status"] == "pending_review"


def test_map_control_warns_first_when_the_verifier_says_none_fits(client_mode: str) -> None:
    """none_fit true: the note says so before the usual review warning (the UI's badge)."""
    proposal = make_proposal("Rule text", FINAL_ORDER, none_fit=True)
    server = mcp_server.create_server(FakeWorkflow(pending_review(proposal)), fake_topic_lookup)
    result = call_tool(server, client_mode, "map_control", {"text": "Rule text"})
    data = result.structured_content
    assert data["none_fit"] is True
    assert data["review_note"].startswith("The LLM verifier says NONE of these topics fits")
    assert "UNREVIEWED SUGGESTIONS" in data["review_note"]
    assert "NONE of these topics fits" in text_of(result)


def test_map_control_auto_accepted_says_no_human_reviewed_it(client_mode: str) -> None:
    """An auto-accepted mapping is reported as a machine decision, never as human-reviewed."""
    server = mcp_server.create_server(FakeWorkflow(auto_decision()), fake_topic_lookup)
    result = call_tool(server, client_mode, "map_control", {"text": "Rule text"})
    assert not result.is_error
    data = result.structured_content
    assert data["thread_id"] == "thread-2"
    assert data["status"] == "auto_accepted"
    assert data["accepted_cre_ids"] == ["333-333"]
    assert (data["embedding_model"], data["prompt_version"]) == ("step6-seed1", "v4")
    assert [c["cre_id"] for c in data["candidates"]] == ["333-333", "111-111", "222-222"]
    assert "NOT REVIEWED BY A HUMAN" in data["review_note"]
    assert "0.85" in data["review_note"]


def test_a_decision_that_is_not_an_auto_accept_fails_loudly() -> None:
    """start() returns a decision only when it auto-accepts; anything else is a workflow bug."""
    with pytest.raises(ValueError, match="'accept'"):
        mcp_server.result_from_decision(auto_decision(action="accept"))


def test_map_control_rejects_blank_text_without_starting_a_mapping(client_mode: str) -> None:
    """A blank rule is the caller's mistake: a readable tool error, and no review item made."""
    workflow = pending_workflow()
    server = mcp_server.create_server(workflow, fake_topic_lookup)
    result = call_tool(server, client_mode, "map_control", {"text": "   "})
    assert result.is_error
    assert "text is empty" in text_of(result)
    assert workflow.queries == []


def test_map_control_rejects_a_text_over_the_api_limit(client_mode: str) -> None:
    """The same 4000-character cap as the HTTP API: a long text never reaches the LLM."""
    workflow = pending_workflow()
    server = mcp_server.create_server(workflow, fake_topic_lookup)
    result = call_tool(server, client_mode, "map_control", {"text": "x" * 4001})
    assert result.is_error
    assert "longer than 4000" in text_of(result)
    assert workflow.queries == []


def test_get_topic_returns_the_topic_and_its_linked_sections(client_mode: str) -> None:
    """The topic comes back whole: name, parents and every linked section."""
    server = mcp_server.create_server(pending_workflow(), fake_topic_lookup)
    result = call_tool(server, client_mode, "get_topic", {"cre_id": "111-111"})
    assert not result.is_error
    assert TopicDetail.model_validate(result.structured_content) == TOPIC


def test_get_topic_unknown_id_is_a_clear_tool_error(client_mode: str) -> None:
    """An unknown id is a tool error the LLM can read, not a crash or an empty topic."""
    server = mcp_server.create_server(pending_workflow(), fake_topic_lookup)
    result = call_tool(server, client_mode, "get_topic", {"cre_id": "000-000"})
    assert result.is_error
    assert result.structured_content is None
    assert "No OpenCRE topic with cre_id '000-000'" in text_of(result)


def fake_services(events: list[str]) -> live_wiring.LiveServices:
    """Live services made of fakes; building and closing them is recorded in `events`."""

    def close() -> None:
        """Record that the services were closed."""
        events.append("close")

    print("loading the model")  # must not reach stdout, which carries the MCP messages
    events.append("build")
    return live_wiring.LiveServices(
        workflow=pending_workflow(), topic_lookup=fake_topic_lookup, close=close
    )


def test_main_serves_over_stdio_then_closes_the_services(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """main() builds the services, serves them over stdio, then closes them; prints go to stderr."""
    events: list[str] = []
    served: list[str] = []

    def fake_build() -> live_wiring.LiveServices:
        """Build fake services instead of the real ones."""
        return fake_services(events)

    def fake_run(self: MCPServer, transport: str = "stdio") -> None:
        """Stand in for the stdio loop: record the transport and the tools it would serve."""
        events.append(f"run {transport}")
        served.extend(sorted(tool.name for tool in asyncio.run(self.list_tools())))

    monkeypatch.setattr(live_wiring, "build_live_services", fake_build)
    monkeypatch.setattr(MCPServer, "run", fake_run)
    mcp_server.main()
    assert events == ["build", "run stdio", "close"]
    assert served == ["get_topic", "map_control"]
    output = capsys.readouterr()
    assert "loading the model" not in output.out
    assert "loading the model" in output.err


def test_main_closes_the_services_even_when_the_server_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A crash of the server still closes the database connection and the other services."""
    events: list[str] = []

    def fake_build() -> live_wiring.LiveServices:
        """Build fake services instead of the real ones."""
        return fake_services(events)

    def failing_run(self: MCPServer, transport: str = "stdio") -> None:
        """Stand in for a stdio loop that crashes."""
        raise RuntimeError("stdio broke")

    monkeypatch.setattr(live_wiring, "build_live_services", fake_build)
    monkeypatch.setattr(MCPServer, "run", failing_run)
    with pytest.raises(RuntimeError, match="stdio broke"):
        mcp_server.main()
    assert events == ["build", "close"]
