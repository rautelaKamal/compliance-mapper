"""MCP server for the live service: the tools `map_control` and `get_topic`.

An MCP client (Claude Desktop, Claude Code, ...) starts this module as a local process and
talks to it over stdio. The tools only call the injected MappingWorkflow and TopicLookup
(compliance_mapper/live_models.py, docs/CONTRACTS.md section 7), so the tests run them with
fakes: no database, no embedding model, no LLM call.

Every mapping is an UNREVIEWED suggestion: a human accepts, rejects or corrects it through
the HTTP API (POST /review/{thread_id}) before it counts. This server cannot review; it only
proposes mappings and looks topics up.

Run (needs the full local setup, see README "MCP server"):
    uv run python -m compliance_mapper.mcp_server
"""

import contextlib
import sys
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from compliance_mapper.live_models import (
    EMBEDDING_MODEL_DESCRIPTION,
    MAX_QUERY_CHARS,
    NONE_FIT_DESCRIPTION,
    PROMPT_VERSION_DESCRIPTION,
    Candidate,
    MappingWorkflow,
    PendingReview,
    SavedDecision,
    TopicDetail,
    TopicLookup,
)

SERVER_NAME = "compliance-mapper"

SERVER_INSTRUCTIONS = (
    "Maps a plain-English security rule (a 'control') to OWASP OpenCRE topics and shows the "
    "sections of other standards linked to those topics. map_control returns UNREVIEWED "
    "suggestions: a human must accept, reject or correct them via the project's HTTP API "
    "(POST /review/{thread_id}) before they count. Never present them as a confirmed mapping."
)

MAP_CONTROL_DESCRIPTION = """\
Map one security rule (a "control") written in plain English to OWASP OpenCRE topics.

Input: text, one rule, e.g. "All admin logins need an OTP".

What happens: search proposes the closest OpenCRE topics (top 10), then an LLM verifier \
judges each one (verdict "match", "related" or "no_match", with a confidence from 0 to 1) \
and puts them in its final order. It also says whether none of the topics fits (none_fit). \
If no LLM gives a usable answer, the topics keep the search order without verdicts, \
verifier is null, none_fit is null and verifier_error says why.

Output: thread_id, status, review_note, query, candidates in their final order (cre_id, \
name, verdict, confidence, retriever_rank = position in the search results), verifier \
("<provider>/<model>" of the LLM that judged) or verifier_error, none_fit (true: the \
verifier says none of the topics fits the rule), accepted_cre_ids, and which embedding \
model and verifier prompt version made the mapping (embedding_model, prompt_version).

IMPORTANT: the candidates are UNREVIEWED SUGGESTIONS, not a decision. A human must accept, \
reject or correct them through this project's HTTP API, POST /review/{thread_id}, before \
they count. Tell the user so, and never present them as the confirmed mapping. status is \
"pending_review" unless an auto-accept threshold is configured; "auto_accepted" means the \
system itself accepted accepted_cre_ids by that confidence threshold, still without a human.

Each call starts a new mapping (a new item in the review queue) and makes LLM calls, so do \
not call it twice for the same text. Use get_topic with a cre_id to see which sections of \
other standards are linked to that topic."""

GET_TOPIC_DESCRIPTION = """\
Look up one OWASP OpenCRE topic by its id.

Input: cre_id, e.g. "616-305" (as returned by map_control).

Output: the topic's cre_id, name, parent_cre_ids, and linked_sections: the sections of \
other standards (e.g. ASVS, NIST 800-53 v5, ISO 27001) that OpenCRE's experts linked to \
the topic ("Linked To" links only), each with standard_name, section_id, section_text and \
hyperlink (null when unknown), sorted by standard and section. section_text is the full \
text only for standards whose licences allow it; ISO 27001, Cloud Controls Matrix and \
ETSI give the title only, and any other standard gives "[text omitted: licence]".

This is OpenCRE's own data about the topic. It does not confirm that the topic fits a \
control: only a human review of a map_control suggestion (POST /review/{thread_id}) does.

Returns a tool error if no topic has this cre_id. Read-only: it changes nothing."""


# The two tools' titles and hints, shared with the remote server (mcp_remote.py), so the two
# servers offer exactly the same tools.
MAP_CONTROL_TITLE = "Map a security control to OpenCRE topics (unreviewed suggestions)"
# It adds a review item and calls an outside LLM provider; it deletes nothing.
MAP_CONTROL_ANNOTATIONS = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=True,
)
GET_TOPIC_TITLE = "Look up an OpenCRE topic and its linked standard sections"
# It only reads the service's own database.
GET_TOPIC_ANNOTATIONS = ToolAnnotations(read_only_hint=True, open_world_hint=False)


class MapControlResult(BaseModel):
    """What map_control returns: the suggested topics of one mapping and its review state."""

    thread_id: str = Field(description="the mapping's id, needed by POST /review/{thread_id}")
    status: Literal["pending_review", "auto_accepted"]
    review_note: str = Field(description="what the status means and what a human must do")
    query: str
    candidates: list[Candidate] = Field(description="final order: the verifier's, if it judged")
    verifier: str | None = Field(description="'<provider>/<model>' of the LLM that judged")
    verifier_error: str | None = Field(description="why no LLM judged, when verifier is null")
    none_fit: bool | None = Field(description=NONE_FIT_DESCRIPTION)
    accepted_cre_ids: list[str] = Field(description="empty unless status is auto_accepted")
    embedding_model: str | None = Field(description=EMBEDDING_MODEL_DESCRIPTION)
    prompt_version: str | None = Field(description=PROMPT_VERSION_DESCRIPTION)


def pending_review_note(thread_id: str, none_fit: bool | None = None) -> str:
    """The plain warning attached to a mapping that waits for a human (the normal case).

    When the verifier says none of the topics fits (none_fit true), the note says so first:
    the MCP client's counterpart of the warning badge reviewers see in the UI.
    """
    no_fit = (
        "The LLM verifier says NONE of these topics fits the rule. " if none_fit is True else ""
    )
    return (
        f"{no_fit}UNREVIEWED SUGGESTIONS, not a decision: no human has checked these topics "
        "yet. A human must accept, reject or correct them via the HTTP API, "
        f"POST /review/{thread_id}, before they count. "
        "Do not present them as the confirmed mapping."
    )


def auto_accepted_note(decision: SavedDecision) -> str:
    """The plain warning attached to a mapping the system accepted by itself (no human)."""
    return (
        "AUTO-ACCEPTED, NOT REVIEWED BY A HUMAN: the system accepted "
        f"{', '.join(decision.cre_ids)} because the verifier's confidence reached the "
        f"auto-accept threshold ({decision.proposal.auto_accept_threshold}). "
        "It is already decided, so it does not wait for review. Treat it as a machine decision."
    )


def result_from_pending(pending: PendingReview) -> MapControlResult:
    """Turn a mapping that waits for review into the tool's answer, candidates in final order."""
    proposal = pending.proposal
    return MapControlResult(
        thread_id=pending.thread_id,
        status="pending_review",
        review_note=pending_review_note(pending.thread_id, proposal.none_fit),
        query=proposal.query,
        candidates=proposal.candidates,
        verifier=proposal.verifier,
        verifier_error=proposal.verifier_error,
        none_fit=proposal.none_fit,
        accepted_cre_ids=[],
        embedding_model=proposal.embedding_model,
        prompt_version=proposal.prompt_version,
    )


def result_from_decision(decision: SavedDecision) -> MapControlResult:
    """Turn an auto-accepted mapping into the tool's answer.

    MappingWorkflow.start returns a decision only when it auto-accepts, so any other action
    here is a bug in the workflow; it fails loudly instead of being shown as a suggestion.
    """
    if decision.action != "auto_accept":
        raise ValueError(f"start() returned a decision with action {decision.action!r}")
    proposal = decision.proposal
    return MapControlResult(
        thread_id=decision.thread_id,
        status="auto_accepted",
        review_note=auto_accepted_note(decision),
        query=decision.query,
        candidates=proposal.candidates,
        verifier=proposal.verifier,
        verifier_error=proposal.verifier_error,
        none_fit=proposal.none_fit,
        accepted_cre_ids=decision.cre_ids,
        embedding_model=proposal.embedding_model,
        prompt_version=proposal.prompt_version,
    )


def map_control_result(workflow: MappingWorkflow, text: str) -> MapControlResult:
    """Start one mapping for `text` and describe it; a blank text is the caller's mistake."""
    if not text.strip():
        raise ToolError("text is empty: give one security rule in plain English")
    if len(text.strip()) > MAX_QUERY_CHARS:
        raise ToolError(f"text is longer than {MAX_QUERY_CHARS} characters: give one rule")
    outcome = workflow.start(text)
    if isinstance(outcome, SavedDecision):
        return result_from_decision(outcome)
    return result_from_pending(outcome)


def topic_detail(topic_lookup: TopicLookup, cre_id: str) -> TopicDetail:
    """Return the topic with its linked sections, or a tool error the client can read."""
    detail = topic_lookup(cre_id)
    if detail is None:
        raise ToolError(
            f"No OpenCRE topic with cre_id {cre_id!r}. "
            "Use a cre_id returned by map_control (ids look like '616-305')."
        )
    return detail


def create_server(workflow: MappingWorkflow, topic_lookup: TopicLookup) -> MCPServer:
    """Build the MCP server with the two tools bound to the given workflow and topic lookup.

    The tool functions are plain (not async): the SDK runs them on a worker thread, so a
    slow mapping (search plus LLM calls) does not block the server. Returning Pydantic
    models gives the client both structured output and the same data as JSON text.
    """
    server: MCPServer = MCPServer(name=SERVER_NAME, instructions=SERVER_INSTRUCTIONS)

    def map_control(
        text: Annotated[str, Field(description="one security rule in plain English")],
    ) -> MapControlResult:
        """Tool body: start a mapping and return its unreviewed suggestions."""
        return map_control_result(workflow, text)

    def get_topic(
        cre_id: Annotated[str, Field(description="an OpenCRE topic id, e.g. '616-305'")],
    ) -> TopicDetail:
        """Tool body: return one topic and the standards' sections linked to it."""
        return topic_detail(topic_lookup, cre_id)

    server.add_tool(
        map_control,
        title=MAP_CONTROL_TITLE,
        description=MAP_CONTROL_DESCRIPTION,
        annotations=MAP_CONTROL_ANNOTATIONS,
    )
    server.add_tool(
        get_topic,
        title=GET_TOPIC_TITLE,
        description=GET_TOPIC_DESCRIPTION,
        annotations=GET_TOPIC_ANNOTATIONS,
    )
    return server


def main() -> None:
    """Build the real live services, serve them over stdio, and close them when it stops.

    live_wiring is imported here, not at the top, so importing this module (tests) never
    loads the database, model or LLM code. Anything printed while the services are built
    goes to stderr: stdout carries the MCP messages, and the SDK guards it only while serving.
    """
    from compliance_mapper.live_wiring import build_live_services

    with contextlib.redirect_stdout(sys.stderr):
        services = build_live_services()
    try:
        server = create_server(services.workflow, services.topic_lookup)
        server.run("stdio")
    finally:
        services.close()


if __name__ == "__main__":
    main()
