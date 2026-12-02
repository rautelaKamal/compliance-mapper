"""HTTP API of the live mapping service (week 3), built with FastAPI.

A client sends one security rule in plain English to POST /map. The workflow retrieves the
top 10 OpenCRE topics, lets the LLM verifier judge them and parks the proposal for a human.
Auto-accept is off (config.LIVE_AUTO_ACCEPT_THRESHOLD is None), so every mapping waits in
the review queue: GET /review lists the queue and POST /review/{thread_id} saves a
reviewer's decision. GET /topics/{cre_id} shows one topic and the sections of standards
that experts linked to it.

The app never builds its own services: create_app() takes the workflow and the topic lookup
as arguments (the shared types are in live_models.py, docs/CONTRACTS.md section 7). Tests
pass in-memory fakes; main() passes the real ones from live_wiring.build_live_services().

Endpoints are plain `def`, not `async def`, because the workflow is synchronous. FastAPI
runs plain `def` endpoints in a thread pool, so a slow LLM call in one request does not
block the others.

Every error body is JSON with a "detail" key (docs/API.md lists the codes). An unexpected
error becomes a generic 500: no traceback or exception message is ever sent to the client.
"""

import argparse
from typing import Annotated, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints

from compliance_mapper.live_models import (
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

# Longest query accepted, in characters (after stripping spaces at both ends). A security
# rule is a sentence or a short paragraph, so this leaves plenty of room. The cap bounds the
# work one request can cause: the whole query goes into the LLM verifier's prompt, which
# costs tokens on a free tier, while the embedder reads only its first max_seq_length tokens
# (embedding.py), so a longer text would not even help retrieval.
MAX_QUERY_CHARS = 4000

# Largest request body accepted, in bytes; FastAPI answers 413 above it before parsing the
# JSON. A 4000-character query fits easily: each character takes at most 12 bytes in JSON
# (an escaped surrogate pair), 48000 bytes in all. Without a cap, a huge body would be read
# into memory before the length check above could reject it.
MAX_BODY_BYTES = 64 * 1024

# The query text: spaces at both ends removed (they carry no meaning), then 1..4000 chars.
QueryText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUERY_CHARS)
]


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


def create_app(workflow: MappingWorkflow, topic_lookup: TopicLookup) -> FastAPI:
    """Build the FastAPI app around a workflow and a topic lookup.

    Both are passed in rather than built here, so the tests can use in-memory fakes and
    main() the real, database-backed services. The endpoints are closures over them.
    """
    app = FastAPI(title="compliance-mapper", version="0.1.0", max_body_size=MAX_BODY_BYTES)
    app.add_exception_handler(Exception, internal_error)

    @app.get("/health")
    def health() -> dict[str, str]:
        """Say the process is up. It does not check the database or the LLM providers."""
        return {"status": "ok"}

    @app.post("/map")
    def map_rule(body: MapRequest) -> MapPending | MapDecided:
        """Map one security rule: retrieve and verify topics, then queue it for review."""
        return map_response(workflow.start(body.query))

    @app.get("/review")
    def list_pending() -> list[PendingReview]:
        """List the mappings waiting for a human, oldest first."""
        return workflow.pending()

    @app.post("/review/{thread_id}")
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

    @app.get("/topics/{cre_id}")
    def topic(cre_id: str) -> TopicDetail:
        """Show one topic and the sections of standards experts linked to it, or 404."""
        detail = topic_lookup(cre_id)
        if detail is None:
            raise HTTPException(404, f"no topic with id {cre_id}")
        return detail

    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read --host and --port from the command line (default 127.0.0.1:8000).

    The default host is the loopback address, so only this machine can reach the API: it
    has no login, and anyone who can reach it can save review decisions.
    """
    parser = argparse.ArgumentParser(description="Serve the compliance-mapper HTTP API.")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=8000, help="port to listen on")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Build the real services, serve the API until it is stopped, then close the services.

    build_live_services is imported here, not at the top of the module, so importing this
    module (as the tests do) never needs Postgres, the embedding model or API keys. The
    finally block closes the services (database connections) however the server stops,
    including Ctrl+C.
    """
    args = parse_args(argv)
    from compliance_mapper.live_wiring import build_live_services

    services = build_live_services()
    try:
        app = create_app(services.workflow, services.topic_lookup)
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        services.close()


if __name__ == "__main__":
    main()
