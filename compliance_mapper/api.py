"""HTTP API of the live mapping service (week 3), built with FastAPI.

A client sends one security rule in plain English to POST /map. The workflow retrieves the
top 10 OpenCRE topics, lets the LLM verifier judge them and parks the proposal for a human.
Auto-accept is off (config.LIVE_AUTO_ACCEPT_THRESHOLD is None), so every mapping waits in
the review queue: GET /review lists the queue and POST /review/{thread_id} saves a
reviewer's decision. GET /topics/{cre_id} shows one topic and the sections of standards
that experts linked to it.

The app never builds its own services: create_app() takes the workflow, the topic lookup
and the API token as arguments (the shared types are in live_models.py, docs/CONTRACTS.md
section 7). Tests pass in-memory fakes; main() passes the real ones from
live_wiring.build_live_services() and the token from this repo's .env.

Every endpoint except GET /health needs the header `Authorization: Bearer <token>`, where
the token is MAPPER_API_TOKEN from the repo's .env (owner decision D2, 2026-12-03). The
token is required whatever address the server listens on: a tunnel (e.g. Cloudflare)
reaches the API from this machine, so listening on 127.0.0.1 does not keep others out.

Endpoints are plain `def`, not `async def`, because the workflow is synchronous. FastAPI
runs plain `def` endpoints in a thread pool, so a slow LLM call in one request does not
block the others.

Every error body is JSON with a "detail" key (docs/API.md lists the codes). An unexpected
error becomes a generic 500: no traceback or exception message is ever sent to the client.
"""

import argparse
import hmac
from typing import Annotated, Literal

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, StringConstraints

from compliance_mapper.env_file import read_key
from compliance_mapper.live_models import (
    MAX_QUERY_CHARS,
    AlreadyDecidedError,
    InvalidDecisionError,
    MappingWorkflow,
    PendingReview,
    ReviewDecision,
    SavedDecision,
    TopicDetail,
    TopicLookup,
    UnknownThreadError,
)

# Largest request body accepted, in bytes; FastAPI answers 413 above it before parsing the
# JSON. A 4000-character query fits easily: each character takes at most 12 bytes in JSON
# (an escaped surrogate pair), 48000 bytes in all. Without a cap, a huge body would be read
# into memory before the length check above could reject it.
MAX_BODY_BYTES = 64 * 1024

# The query text: spaces at both ends removed (they carry no meaning), then 1..4000 chars.
QueryText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUERY_CHARS)
]

# The name of the API token in this repo's .env. Read only from there (env_file.read_key),
# never from the process environment, like the LLM keys.
API_TOKEN_KEY = "MAPPER_API_TOKEN"

# The shortest token accepted, so an empty, placeholder or guessable token is never used by
# mistake. secrets.token_urlsafe(32) makes a 43-character token from 32 random bytes.
MIN_TOKEN_CHARS = 32

# How to make a good token. Shown when the token is missing or not accepted.
MAKE_TOKEN_HINT = (
    'make one with python -c "import secrets; print(secrets.token_urlsafe(32))" '
    f"and set it as {API_TOKEN_KEY} in this repo's .env"
)

# The one 401 detail. It is the same for a missing header, another scheme and a wrong token,
# so it tells a caller nothing about which part was wrong, and it never contains a token.
AUTH_FAILED_DETAIL = "missing or invalid API token"

# Reads the Authorization header. With auto_error=False it never answers by itself: it
# returns the scheme and token of `Authorization: Bearer <token>` (the scheme name in any
# case), or None when the header is missing, empty or uses another scheme. It also marks the
# protected endpoints in the OpenAPI schema, so /docs shows an "Authorize" button.
bearer_header = HTTPBearer(auto_error=False, description=f"{API_TOKEN_KEY} from the API's .env")


def check_api_token(token: str) -> str:
    """Return the API token if it can be used; raise ValueError if not.

    It must be at least MIN_TOKEN_CHARS long, so an empty or weak token is refused instead
    of protecting nothing. It must be one word of printable ASCII, because a space, a line
    break or a non-ASCII character cannot be sent in an HTTP header by the UI or the MCP
    thin client (the same rule as mcp_remote.check_token). The error never contains it.
    """
    if len(token) < MIN_TOKEN_CHARS:
        raise ValueError(f"{API_TOKEN_KEY} must be at least {MIN_TOKEN_CHARS} characters long")
    if not token.isascii() or not token.isprintable() or " " in token:
        raise ValueError(f"{API_TOKEN_KEY} must be one word of printable ASCII characters")
    return token


def token_matches(given: str | None, expected: str) -> bool:
    """True only if the token the client sent equals the API's token.

    hmac.compare_digest takes as long when the first characters are right as when none
    are, so the response time does not let an attacker guess the token one character at a
    time (only a difference in length can show). It is given bytes, because it refuses a
    str with non-ASCII characters, which a client may send.
    """
    if given is None:
        return False
    return hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


class MapRequest(BaseModel):
    """The body of POST /map: one security rule in plain English."""

    query: QueryText


class MapPending(BaseModel):
    """The answer of POST /map when the mapping waits for a human (always, for now)."""

    status: Literal["pending_review"] = "pending_review"
    pending: PendingReview


class MapDecided(BaseModel):
    """The answer of POST /map when the mapping was auto-accepted (needs a threshold)."""

    status: Literal["decided"] = "decided"
    decision: SavedDecision


def map_response(result: PendingReview | SavedDecision) -> MapPending | MapDecided:
    """Wrap the workflow's answer in the envelope POST /map returns.

    The "status" field tells a client which of the two shapes it got, so it never has to
    guess from the keys.
    """
    if isinstance(result, PendingReview):
        return MapPending(pending=result)
    return MapDecided(decision=result)


def internal_error(request: Request, exc: Exception) -> JSONResponse:
    """Answer any unexpected error with a generic 500 that reveals nothing.

    A traceback or an exception message could expose database details, file paths or keys,
    so the client gets a fixed text. Starlette re-raises the error after this response is
    sent, so uvicorn still logs the full traceback on the server for debugging.
    """
    return JSONResponse(status_code=500, content={"detail": "internal server error"})


def create_app(workflow: MappingWorkflow, topic_lookup: TopicLookup, api_token: str) -> FastAPI:
    """Build the FastAPI app around a workflow, a topic lookup and the API token.

    All three are passed in rather than built or read here, so the tests can use in-memory
    fakes and a made-up token, and main() the real services and the token from .env. The
    endpoints are closures over them. A token check_api_token refuses raises ValueError, so
    an app protected by an empty or weak token is never built.
    """
    expected_token = check_api_token(api_token)

    def require_token(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_header)],
    ) -> None:
        """Let a request through only if it carries `Authorization: Bearer <the API token>`.

        Anything else (no header, another scheme, a wrong token) is a 401 with one fixed
        detail and `WWW-Authenticate: Bearer`, the standard answer that says a bearer token
        is needed. FastAPI runs this before the endpoint, so a refused request never reaches
        the workflow or the topic lookup.
        """
        given = None if credentials is None else credentials.credentials
        if not token_matches(given, expected_token):
            raise HTTPException(401, AUTH_FAILED_DETAIL, headers={"WWW-Authenticate": "Bearer"})

    # Added to every endpoint except /health, which a load balancer or container healthcheck
    # calls without a token.
    needs_token = [Depends(require_token)]

    app = FastAPI(title="compliance-mapper", version="0.1.0", max_body_size=MAX_BODY_BYTES)
    app.add_exception_handler(Exception, internal_error)

    @app.get("/health")
    def health() -> dict[str, str]:
        """Say the process is up. It does not check the database or the LLM providers."""
        return {"status": "ok"}

    @app.post("/map", dependencies=needs_token)
    def map_rule(body: MapRequest) -> MapPending | MapDecided:
        """Map one security rule: retrieve and verify topics, then queue it for review."""
        return map_response(workflow.start(body.query))

    @app.get("/review", dependencies=needs_token)
    def list_pending() -> list[PendingReview]:
        """List the mappings waiting for a human, oldest first."""
        return workflow.pending()

    @app.post("/review/{thread_id}", dependencies=needs_token)
    def review(thread_id: str, decision: ReviewDecision) -> SavedDecision:
        """Save a reviewer's decision on one pending mapping.

        The workflow checks the decision against the proposal; its three expected errors
        become 404 (no such mapping), 409 (already decided) and 422 (the decision does not
        fit the proposal, with the workflow's reason as the detail).
        """
        try:
            return workflow.review(thread_id, decision)
        except UnknownThreadError as exc:
            raise HTTPException(404, f"no mapping with thread id {thread_id}") from exc
        except AlreadyDecidedError as exc:
            raise HTTPException(409, f"mapping {thread_id} was already decided") from exc
        except InvalidDecisionError as exc:
            detail = str(exc) or "the decision does not fit the proposal"
            raise HTTPException(422, detail) from exc

    @app.get("/topics/{cre_id}", dependencies=needs_token)
    def topic(cre_id: str) -> TopicDetail:
        """Show one topic and the sections of standards experts linked to it, or 404."""
        detail = topic_lookup(cre_id)
        if detail is None:
            raise HTTPException(404, f"no topic with id {cre_id}")
        return detail

    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read --host and --port from the command line (default 127.0.0.1:8000).

    The default host is the loopback address, so only this machine can connect directly.
    That alone is not protection (a tunnel connects from this machine too), so every
    endpoint but /health also needs the API token, whatever the host.
    """
    parser = argparse.ArgumentParser(description="Serve the compliance-mapper HTTP API.")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=8000, help="port to listen on")
    return parser.parse_args(argv)


def load_api_token() -> str:
    """Read MAPPER_API_TOKEN from this repo's .env and check it, or stop with a clear message.

    It is read only from .env (read_key), never from the process environment. A missing,
    empty or unusable token stops the program with a message that names the variable and
    says how to make a token; no message ever contains a token value.
    """
    try:
        token = read_key(API_TOKEN_KEY)
    except SystemExit as exc:  # read_key's message names the file and the variable only
        raise SystemExit(f"{exc.code}; {MAKE_TOKEN_HINT}") from None
    try:
        return check_api_token(token)
    except ValueError as exc:
        raise SystemExit(f"{exc}; {MAKE_TOKEN_HINT}") from None


def main(argv: list[str] | None = None) -> None:
    """Read the API token, build the real services, serve the API, then close the services.

    The token is read first, so a missing one stops the program before any database
    connection is opened or any model is loaded. It is required whatever --host is: a
    Cloudflare tunnel reaches the API from localhost, so loopback is not a safe exception.
    build_live_services is imported here, not at the top of the module, so importing this
    module (as the tests do) never needs Postgres, the embedding model or API keys. The
    finally block closes the services (database connections) however the server stops,
    including Ctrl+C.
    """
    args = parse_args(argv)
    api_token = load_api_token()
    from compliance_mapper.live_wiring import build_live_services

    services = build_live_services()
    try:
        app = create_app(services.workflow, services.topic_lookup, api_token)
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        services.close()


if __name__ == "__main__":
    main()
