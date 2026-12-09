"""MCP server that is a thin client of the deployed HTTP API: no model, no database, no LLM.

It offers the same two tools as compliance_mapper/mcp_server.py, `map_control` and
`get_topic`, with the same names, descriptions and result shapes, but each tool call is one
HTTP request to the deployed API (compliance_mapper/api.py, docs/API.md):

- map_control(text) -> POST {api_url}/map with {"query": text};
- get_topic(cre_id) -> GET {api_url}/topics/{cre_id}.

So an outside user needs only `uv` and this repo: the embedding model, the database and the
LLM keys all stay on the deployed service. Setup for MCP clients: docs/MCP-REMOTE.md.

The wording is reused, not copied: the tool descriptions, the result model, the review
notes and the input and not-found errors come from mcp_server.py, which imports only
pydantic, the mcp SDK and live_models.py (no database, model or live_wiring). Every
mapping is still an UNREVIEWED suggestion; the note also says where a human reviews it.

HTTP goes through the standard library (urllib.request), as the project rules require.
Every failure (no answer, timeout, an HTTP error) becomes a ToolError the client can read;
an error answer is shown only through its JSON "detail", never its raw body. Redirects are
not followed, so the optional bearer token is never sent to another host.

Run (over stdio, for an MCP client; nothing but MCP messages goes to stdout):
    uv run --extra api python -m compliance_mapper.mcp_remote --api-url https://<host>
"""

import argparse
import http.client
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from typing import IO, Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field, ValidationError

from compliance_mapper.live_models import (
    PendingReview,
    ReviewDecision,
    SavedDecision,
    TopicDetail,
    TopicLookup,
)
from compliance_mapper.mcp_server import (
    GET_TOPIC_ANNOTATIONS,
    GET_TOPIC_DESCRIPTION,
    GET_TOPIC_TITLE,
    MAP_CONTROL_ANNOTATIONS,
    MAP_CONTROL_DESCRIPTION,
    MAP_CONTROL_TITLE,
    SERVER_INSTRUCTIONS,
    SERVER_NAME,
    MapControlResult,
    map_control_result,
    topic_detail,
)

API_URL_ENV = "COMPLIANCE_MAPPER_API_URL"
API_TOKEN_ENV = "COMPLIANCE_MAPPER_API_TOKEN"
UI_URL_ENV = "COMPLIANCE_MAPPER_UI_URL"

# POST /map can be slow: after a start the first mapping loads the embedding model
# (step 6b's fine-tuned bge-m3, README "MCP server") before the LLM verifier runs, and on
# a slow host that can take a minute or two. 180 s leaves room for that; later mappings
# take seconds.
MAP_TIMEOUT_SECONDS = 180.0
# GET /topics/{cre_id} only reads the database (no model, no LLM), so it gets a short limit.
TOPIC_TIMEOUT_SECONDS = 30.0

# Largest answer read, in bytes. A topic with all its linked sections is far smaller; the
# cap only stops a wrong URL from streaming something huge into memory.
MAX_ANSWER_BYTES = 10 * 1024 * 1024
# Largest error body read. Error bodies are small: a FastAPI 422 list echoes the rejected
# input, but map_control checks the text's length before sending it. A body cut at this
# size is no longer valid JSON, so the status name is shown instead of its detail.
MAX_ERROR_BYTES = 64 * 1024
# Longest error detail passed on to the client, in characters.
MAX_DETAIL_CHARS = 300
# How the API's 404 for an unknown topic id begins (compliance_mapper/api.py, GET /topics).
MISSING_TOPIC_DETAIL = "no topic with id"

# Plain http is allowed only to these hosts (a local API); anything else must be https.
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
USER_AGENT = "compliance-mapper-mcp-remote/0.1"


# ---------------------------------------------------------------- settings


def check_base_url(url: str, what: str) -> str:
    """Check a base URL and return it without a trailing slash, or raise ValueError.

    https is required, except plain http to localhost (a local API). A user name or
    password in the URL is refused: it would show up in messages, and a token belongs in
    COMPLIANCE_MAPPER_API_TOKEN. The URL itself is never echoed in the error.
    """
    if not url.isprintable() or " " in url:
        raise ValueError(f"the {what} must not contain spaces or control characters")
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("https", "http") or not parts.hostname:
        raise ValueError(f"the {what} must be like https://<your-space>.hf.space")
    if parts.scheme == "http" and parts.hostname not in LOCAL_HOSTS:
        raise ValueError(f"the {what} must use https (plain http only for localhost)")
    if parts.username is not None or parts.password is not None:
        raise ValueError(f"the {what} must not contain a user name or password")
    if parts.query or parts.fragment:
        raise ValueError(f"the {what} must not have a ?query or a #fragment")
    try:
        _ = parts.port  # urlsplit checks the port only when it is read
    except ValueError:
        raise ValueError(f"the {what} has an invalid port") from None
    return url.rstrip("/")


def check_token(token: str) -> str:
    """Check the bearer token is one word of printable ASCII, or raise ValueError.

    A space, a line break or a non-ASCII character cannot go into an HTTP header. The
    error message never contains the token.
    """
    if not token or not token.isascii() or not token.isprintable() or " " in token:
        raise ValueError(f"{API_TOKEN_ENV} must be one word of printable ASCII characters")
    return token


def setting(flag_value: str | None, env_value: str | None) -> str | None:
    """Pick a setting: the command-line flag wins over the environment; blank means unset."""
    for value in (flag_value, env_value):
        if value is not None and value.strip():
            return value.strip()
    return None


def resolve_api_url(flag_value: str | None, env_value: str | None) -> str:
    """The API base URL from --api-url or COMPLIANCE_MAPPER_API_URL; one of them is required."""
    url = setting(flag_value, env_value)
    if url is None:
        raise ValueError(
            f"no API URL: pass --api-url or set {API_URL_ENV}, e.g. https://<your-space>.hf.space"
        )
    return check_base_url(url, "API URL")


def resolve_ui_url(flag_value: str | None, env_value: str | None) -> str | None:
    """The review UI's URL from --ui-url or COMPLIANCE_MAPPER_UI_URL, if one is configured."""
    url = setting(flag_value, env_value)
    return None if url is None else check_base_url(url, "UI URL")


def resolve_token(env_value: str | None) -> str | None:
    """The optional bearer token from COMPLIANCE_MAPPER_API_TOKEN; blank or unset is None."""
    if env_value is None or not env_value.strip():
        return None
    return check_token(env_value.strip())


# ---------------------------------------------------------------- requests


def api_request(
    url: str, token: str | None, body: dict[str, str] | None = None
) -> urllib.request.Request:
    """Build one request: a GET, or a POST with a JSON body; the token only if one is set."""
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if body is None:
        return urllib.request.Request(url, headers=headers, method="GET")
    headers["Content-Type"] = "application/json"
    data = json.dumps(body).encode("utf-8")
    return urllib.request.Request(url, data=data, headers=headers, method="POST")


def map_request(api_url: str, text: str, token: str | None) -> urllib.request.Request:
    """The POST /map request for one rule; the API itself strips spaces at both ends."""
    return api_request(f"{api_url}/map", token, {"query": text})


def topic_request(api_url: str, cre_id: str, token: str | None) -> urllib.request.Request:
    """The GET /topics/{cre_id} request; the id is URL-encoded, so it stays one path part."""
    return api_request(f"{api_url}/topics/{urllib.parse.quote(cre_id, safe='')}", token)


class RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Do not follow redirects: the 3xx answer comes back as an HTTPError instead.

    urllib would copy every header, the bearer token included, to the new address, which
    can be another host, and it would turn a POST /map redirected with 301, 302 or 303
    into a GET.
    """

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        """Refuse every redirect; urllib then raises an HTTPError with the 3xx code."""
        return None


OPENER = urllib.request.build_opener(RefuseRedirects)


def send(request: urllib.request.Request, timeout: float) -> tuple[int, bytes]:
    """Send one request and return (HTTP status, body) for any HTTP answer, error or not.

    No answer at all (refused connection, unknown host, TLS failure, timeout) raises a
    readable ToolError. An error status is returned, not raised, so each caller decides
    what it means (a 404 is "no such topic" for GET /topics).
    """
    try:
        with OPENER.open(request, timeout=timeout) as response:
            status: int = response.status
            body: bytes = response.read(MAX_ANSWER_BYTES + 1)
    except urllib.error.HTTPError as error:
        return error.code, read_error_body(error)
    except (OSError, http.client.HTTPException) as error:
        raise no_answer_error(request, timeout, error) from None
    if len(body) > MAX_ANSWER_BYTES:
        raise ToolError(f"The answer to {target_of(request)} is larger than {MAX_ANSWER_BYTES} B.")
    return status, body


def read_error_body(error: urllib.error.HTTPError) -> bytes:
    """Read the start of an error answer's body (b"" if it cannot be read), then close it."""
    try:
        return error.read(MAX_ERROR_BYTES)
    except (OSError, http.client.HTTPException):
        return b""
    finally:
        error.close()


# ---------------------------------------------------------------- answers


def target_of(request: urllib.request.Request) -> str:
    """Name a request in messages, e.g. "POST https://host/map" (the URL holds no secret)."""
    return f"{request.get_method()} {request.full_url}"


def shorten(text: str) -> str:
    """Cut a text to MAX_DETAIL_CHARS characters, so one error cannot flood the client."""
    if len(text) <= MAX_DETAIL_CHARS:
        return text
    return text[:MAX_DETAIL_CHARS] + "..."


def no_answer_error(
    request: urllib.request.Request, timeout: float, error: BaseException
) -> ToolError:
    """Explain a request that got no HTTP answer: a timeout, or the API could not be reached.

    After a POST /map timeout the server may still finish the mapping and queue it, so the
    message says to look in the review queue before sending the same rule again.
    """
    reason = error.reason if isinstance(error, urllib.error.URLError) else error
    if isinstance(reason, TimeoutError):
        message = (
            f"The compliance-mapper API did not answer {target_of(request)} within "
            f"{timeout:g} seconds. A free-tier host that was asleep can take minutes to start."
        )
        if request.get_method() == "POST":
            message += (
                " The mapping may still be created on the server: look for it in the review "
                "queue (GET /review) before you send the same rule again."
            )
        return ToolError(message)
    if isinstance(reason, ConnectionRefusedError):
        detail = "connection refused"
    else:
        detail = shorten(str(reason)) or type(reason).__name__
    return ToolError(
        f"Could not reach the compliance-mapper API for {target_of(request)} ({detail}). "
        f"Check --api-url or {API_URL_ENV}, and that the service is running."
    )


def describe_validation_error(item: Any) -> str:
    """One entry of a FastAPI 422 list as "where: message"; the rejected input is left out."""
    if not isinstance(item, dict) or not isinstance(item.get("msg"), str):
        return "invalid request"
    loc = item.get("loc")
    where = ".".join(str(part) for part in loc) if isinstance(loc, list) else ""
    return f"{where}: {item['msg']}" if where else str(item["msg"])


def error_detail(body: bytes) -> str | None:
    """The "detail" of an error body ({"detail": ...}, docs/API.md), or None without one.

    detail is a string, or a list of errors when FastAPI rejected the request body (422).
    Only detail is ever shown: the rest of the body, or a non-JSON body such as a proxy's
    HTML error page, is never passed on.
    """
    try:
        data = json.loads(body)
    except ValueError:  # not JSON, or not valid UTF-8
        return None
    detail = data.get("detail") if isinstance(data, dict) else None
    if isinstance(detail, str) and detail:
        return shorten(detail)
    if isinstance(detail, list) and detail:
        return shorten("; ".join(describe_validation_error(item) for item in detail))
    return None


def status_phrase(status: int) -> str:
    """The standard name of an HTTP status, e.g. 502 -> "Bad Gateway"."""
    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return "unknown status"


def answer_error(status: int, body: bytes) -> ToolError:
    """Turn an HTTP error answer into a readable ToolError with the API's detail and a hint."""
    said = f"HTTP {status}: {error_detail(body) or status_phrase(status)}"
    if 300 <= status < 400:
        return ToolError(
            f"The compliance-mapper API answered with a redirect ({said}), which this MCP "
            f"server does not follow. Set {API_URL_ENV} to the API's final https address."
        )
    if status in (401, 403):
        return ToolError(
            f"The compliance-mapper API refused access ({said}). Check {API_TOKEN_ENV}."
        )
    if status == 404:
        return ToolError(
            f"The compliance-mapper API has no such endpoint ({said}). "
            f"Check that {API_URL_ENV} is the API's base URL."
        )
    if status >= 500:
        return ToolError(f"The compliance-mapper API failed ({said}). Try again later.")
    return ToolError(f"The compliance-mapper API rejected the request ({said}).")


def unexpected_answer_error(what: str) -> ToolError:
    """The error for a success answer that is not the JSON shape docs/API.md describes."""
    return ToolError(
        f"The answer to {what} is not what this MCP server expects. Is {API_URL_ENV} the "
        "compliance-mapper API, at the same version as this repo?"
    )


def answer_json(body: bytes, what: str) -> Any:
    """Parse a success answer's JSON, or raise a readable ToolError if it is not JSON."""
    try:
        return json.loads(body)
    except ValueError:
        raise unexpected_answer_error(what) from None


def outcome_from_envelope(data: Any) -> PendingReview | SavedDecision:
    """Read the POST /map envelope; its "status" says which of the two shapes it holds.

    "pending_review" carries a PendingReview under "pending" (always, for now), "decided"
    a SavedDecision under "decision" (only once auto-accept exists). The same Pydantic
    models as the API check the shape.
    """
    if not isinstance(data, dict):
        raise unexpected_answer_error("POST /map")
    try:
        if data.get("status") == "pending_review":
            return PendingReview.model_validate(data.get("pending"))
        if data.get("status") == "decided":
            return SavedDecision.model_validate(data.get("decision"))
    except ValidationError:
        raise unexpected_answer_error("POST /map") from None
    raise unexpected_answer_error("POST /map")


def outcome_from_map_answer(status: int, body: bytes) -> PendingReview | SavedDecision:
    """The mapping POST /map answered with, or a readable ToolError for an error answer."""
    if not 200 <= status < 300:
        raise answer_error(status, body)
    return outcome_from_envelope(answer_json(body, "POST /map"))


def topic_from_answer(status: int, body: bytes) -> TopicDetail | None:
    """The topic GET /topics/{cre_id} answered with; None when the API says there is none.

    Only the API's own "no topic" 404 means a missing topic. Any other 404 (for example a
    wrong base URL, where every path is "Not Found") is an error that says to check the URL.
    """
    if status == 404 and (error_detail(body) or "").startswith(MISSING_TOPIC_DETAIL):
        return None
    if not 200 <= status < 300:
        raise answer_error(status, body)
    data = answer_json(body, "GET /topics/{cre_id}")
    try:
        return TopicDetail.model_validate(data)
    except ValidationError:
        raise unexpected_answer_error("GET /topics/{cre_id}") from None


# ---------------------------------------------------------------- the workflow and lookup


class RemoteWorkflow:
    """The MappingWorkflow protocol (live_models.py) over HTTP: start() is POST /map.

    It exists so map_control_result from mcp_server.py, with its input checks and their
    wording, can be reused as it is; that function only calls start(). Reviewing stays
    with a human in the HTTP API or the UI, so pending() and review() are not offered.
    """

    def __init__(self, api_url: str, token: str | None, timeout: float) -> None:
        """Remember where the API is, the optional token and the POST /map time limit."""
        self.api_url = api_url
        self._token = token
        self.timeout = timeout

    def start(self, query: str) -> PendingReview | SavedDecision:
        """Map one rule on the deployed API and return the pending review (or the decision)."""
        status, body = send(map_request(self.api_url, query, self._token), self.timeout)
        return outcome_from_map_answer(status, body)

    def pending(self) -> list[PendingReview]:
        """Not offered: the review queue is read in the HTTP API (GET /review) or the UI."""
        raise NotImplementedError("the remote MCP server does not read the review queue")

    def review(self, thread_id: str, decision: ReviewDecision) -> SavedDecision:
        """Not offered: a human reviews through the HTTP API or the UI, never this server."""
        raise NotImplementedError("the MCP server never reviews: a human does, via the API")


def remote_topic_lookup(api_url: str, token: str | None, timeout: float) -> TopicLookup:
    """A TopicLookup (live_models.py) that asks the deployed API: GET /topics/{cre_id}.

    It returns None for a 404, so topic_detail from mcp_server.py raises its usual
    "No OpenCRE topic with cre_id ..." error.
    """

    def lookup(cre_id: str) -> TopicDetail | None:
        """Fetch one topic, or None when the API has no topic with this id."""
        status, body = send(topic_request(api_url, cre_id, token), timeout)
        return topic_from_answer(status, body)

    return lookup


def review_location(api_url: str, thread_id: str, ui_url: str | None) -> str:
    """Tell where a human reviews this mapping: the review UI if configured, and the API."""
    endpoint = f"POST {api_url}/review/{urllib.parse.quote(thread_id, safe='')}"
    if ui_url is None:
        return f"Review it on the deployed API: {endpoint}."
    return f"Review it in the review UI at {ui_url}, or on the deployed API: {endpoint}."


def with_review_location(
    result: MapControlResult, api_url: str, ui_url: str | None
) -> MapControlResult:
    """Add where to review to a pending mapping's note; an auto-accepted one awaits none."""
    if result.status != "pending_review":
        return result
    note = f"{result.review_note} {review_location(api_url, result.thread_id, ui_url)}"
    return result.model_copy(update={"review_note": note})


# ---------------------------------------------------------------- the server


def create_remote_server(
    api_url: str,
    *,
    token: str | None = None,
    ui_url: str | None = None,
    map_timeout: float = MAP_TIMEOUT_SECONDS,
    topic_timeout: float = TOPIC_TIMEOUT_SECONDS,
) -> MCPServer:
    """Build the MCP server whose two tools call the deployed API at api_url.

    Same tool names, titles, descriptions, hints and result types as
    mcp_server.create_server (tests/test_mcp_remote.py checks the two tool lists are
    equal). The URLs and the token are checked here and raise ValueError if unusable.
    The tool functions are plain (not async): the SDK runs them on a worker thread, so
    waiting for the API does not block the server.
    """
    api_url = check_base_url(api_url, "API URL")
    ui_url = None if ui_url is None else check_base_url(ui_url, "UI URL")
    token = None if token is None else check_token(token)
    workflow = RemoteWorkflow(api_url, token, map_timeout)
    topic_lookup = remote_topic_lookup(api_url, token, topic_timeout)
    server: MCPServer = MCPServer(name=SERVER_NAME, instructions=SERVER_INSTRUCTIONS)

    def map_control(
        text: Annotated[str, Field(description="one security rule in plain English")],
    ) -> MapControlResult:
        """Tool body: map the rule on the deployed API; return its unreviewed suggestions."""
        return with_review_location(map_control_result(workflow, text), api_url, ui_url)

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


def positive_seconds(text: str) -> float:
    """argparse type for a time limit: a number of seconds above zero."""
    try:
        seconds = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not seconds > 0:
        raise argparse.ArgumentTypeError("must be above 0 seconds")
    return seconds


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line; each URL flag falls back to its environment variable."""
    parser = argparse.ArgumentParser(
        prog="python -m compliance_mapper.mcp_remote",
        description="MCP server (stdio) that calls the deployed compliance-mapper HTTP API.",
    )
    parser.add_argument("--api-url", help=f"the API's base URL (default: ${API_URL_ENV})")
    parser.add_argument("--ui-url", help=f"the review UI's URL, if any (default: ${UI_URL_ENV})")
    parser.add_argument(
        "--map-timeout",
        type=positive_seconds,
        default=MAP_TIMEOUT_SECONDS,
        help="seconds to wait for POST /map (default: %(default)s)",
    )
    parser.add_argument(
        "--topic-timeout",
        type=positive_seconds,
        default=TOPIC_TIMEOUT_SECONDS,
        help="seconds to wait for GET /topics/{cre_id} (default: %(default)s)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Read the settings, then serve the two tools over stdio until the client stops.

    A setting that cannot work stops the process with a message on stderr. stdout carries
    only MCP messages, so the one start-up line also goes to stderr; it says whether a
    token is set, never the token itself.
    """
    args = parse_args(argv)
    try:
        api_url = resolve_api_url(args.api_url, os.environ.get(API_URL_ENV))
        ui_url = resolve_ui_url(args.ui_url, os.environ.get(UI_URL_ENV))
        token = resolve_token(os.environ.get(API_TOKEN_ENV))
    except ValueError as exc:
        sys.exit(f"compliance-mapper MCP (remote): {exc}")
    token_state = "set" if token is not None else "not set"
    print(f"compliance-mapper MCP (remote): API {api_url}, token {token_state}", file=sys.stderr)
    server = create_remote_server(
        api_url,
        token=token,
        ui_url=ui_url,
        map_timeout=args.map_timeout,
        topic_timeout=args.topic_timeout,
    )
    server.run("stdio")


if __name__ == "__main__":
    main()
