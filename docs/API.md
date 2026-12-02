# HTTP API (week 3)

Code: `compliance_mapper/api.py` (FastAPI). Tests: `tests/test_api.py`. Shared types:
`compliance_mapper/live_models.py`, contract in `docs/CONTRACTS.md` section 7.

One mapping: `POST /map` retrieves the top 10 OpenCRE topics for a rule, the LLM verifier
judges them, and the proposal waits for a human. Auto-accept is off
(`config.LIVE_AUTO_ACCEPT_THRESHOLD` is `None`), so **every** mapping goes to the review
queue: `GET /review` lists it, `POST /review/{thread_id}` saves the decision.

The API has no login. It listens on `127.0.0.1` by default, so only this machine can reach
it.

## Endpoints

| method and path | body | answer |
|---|---|---|
| `GET /health` | none | `{"status": "ok"}` (the process is up; database and LLM not checked) |
| `POST /map` | `{"query": "<rule>"}` | `{"status": "pending_review", "pending": PendingReview}`, or `{"status": "decided", "decision": SavedDecision}` once auto-accept exists |
| `GET /review` | none | `list[PendingReview]`, oldest first |
| `POST /review/{thread_id}` | `ReviewDecision` | `SavedDecision` |
| `GET /topics/{cre_id}` | none | `TopicDetail` |

`query`: spaces at both ends are removed; then it must be 1 to 4000 characters
(`MAX_QUERY_CHARS`). A rule is a sentence or a short paragraph; the cap bounds the LLM
prompt one request can cause.

How a query is searched is the scored step 1b, unchanged (owner, 2026-12-03): the dense
search reads the whole query, and the keyword (full-text) search reads **only its first
line**. Step 1b was measured that way, because a NIST query is "title + newline +
statement". A one-line rule is searched whole by both. For a rule over several lines, put
its key words on the first line.

`ReviewDecision` (checked when the body is parsed, so a bad one is a 422 before the
workflow runs):

- `accept`: `cre_ids` = one or more of the proposal's candidates (the workflow checks they
  were proposed);
- `reject`: no `cre_ids` (none of the candidates fits);
- `correct`: `cre_ids` = the right topic(s), any existing topic id (the workflow checks
  they exist);
- `reviewer`: required, non-empty; `note`: optional; `cre_ids` may not repeat an id.

FastAPI also serves `GET /docs` (interactive Swagger UI; the browser loads its scripts from
cdn.jsdelivr.net) and `GET /openapi.json` (the schema of every model above).

## Examples

The bodies below were printed by running the app on the **fake** workflow in
`tests/test_api.py` (re-wrapped for reading; the second `proposal` is shortened). The
topics, names and confidences are made up, not real results.

```bash
curl -s -X POST http://127.0.0.1:8000/map -H 'content-type: application/json' \
  -d '{"query": "All admin logins need an OTP"}'
```

```json
{"status": "pending_review",
 "pending": {"thread_id": "thread-1",
             "proposal": {"query": "All admin logins need an OTP",
                          "candidates": [
                            {"cre_id": "111-111", "name": "MFA", "retriever_rank": 2,
                             "verdict": "match", "confidence": 0.9},
                            {"cre_id": "222-222", "name": "Sessions", "retriever_rank": 1,
                             "verdict": "related", "confidence": 0.4}],
                          "verifier": "fake/verifier", "verifier_error": null,
                          "auto_accept_threshold": null, "auto_accepted": false},
             "created_at": "2026-12-03T12:00:00Z"}}
```

```bash
curl -s http://127.0.0.1:8000/review
curl -s -X POST http://127.0.0.1:8000/review/thread-1 -H 'content-type: application/json' \
  -d '{"action": "accept", "cre_ids": ["111-111"], "reviewer": "rev-1", "note": "ok"}'
```

```json
{"thread_id": "thread-1", "query": "All admin logins need an OTP", "action": "accept",
 "cre_ids": ["111-111"], "reviewer": "rev-1", "note": "ok",
 "proposal": {"...": "the proposal, as in the pending review"},
 "decided_at": "2026-12-03T12:00:00Z"}
```

```bash
curl -s http://127.0.0.1:8000/topics/111-111
```

```json
{"cre_id": "111-111", "name": "Multi-factor authentication", "parent_cre_ids": ["000-001"],
 "linked_sections": [{"standard_name": "ASVS", "section_id": "V2.8.1",
                      "section_text": "Verify that time-based OTPs have a defined lifetime.",
                      "hyperlink": "https://example.org/asvs#v2.8.1"}]}
```

## Errors

Error bodies are JSON `{"detail": ...}`. No traceback or exception message is ever sent.

| code | when | `detail` |
|---|---|---|
| 404 | `POST /review/{thread_id}`: no mapping with that id (`UnknownThreadError`) | `"no mapping with thread id <id>"` |
| 404 | `GET /topics/{cre_id}`: no such topic | `"no topic with id <id>"` |
| 404 | unknown path | `"Not Found"` |
| 409 | the mapping was already decided (`AlreadyDecidedError`) | `"mapping <id> was already decided"` |
| 422 | the decision does not fit the proposal (`InvalidDecisionError`), e.g. accepts a topic that was not proposed | the workflow's reason, as text |
| 422 | the body fails validation: blank or too long `query`, `reject` with ids, `accept`/`correct` without ids, duplicate ids, missing `reviewer`, unknown `action` | FastAPI's list of errors, e.g. `[{"type": "string_too_short", "loc": ["body", "query"], "msg": "String should have at least 1 character", ...}]` |
| 413 | the request body is over 64 KiB (`MAX_BODY_BYTES`, checked before parsing) | `"Content Too Large"`; when the request sent a `Content-Length` header, Starlette answers with that plain text, not JSON |
| 500 | anything unexpected (e.g. the database is down) | `"internal server error"`; uvicorn logs the full traceback on the server |

So a 422 `detail` is a string when the workflow refused the decision, and a list when the
body itself was invalid.

## How to run

The real services are built by `compliance_mapper.live_wiring.build_live_services()`.
It needs Postgres with both migrations applied and the live index built, and a
`GROQ_API_KEY` in this repo's `.env` (a `GEMINI_API_KEY` there adds the live-only fallback
LLM). It refuses to start while a shell variable could redirect the prompts or switch on
LangSmith's global tracing; live tracing is switched on in `.env` (`docs/TRACING.md`).

```bash
uv sync --extra embed --extra llm --extra api   # embedder, LLM clients, FastAPI/uvicorn
docker compose up -d --wait
uv run python -m scripts.migrate                # adds the mappings table (002_mappings.sql)
uv run python -m scripts.embed_topics --live    # the live index: every standard's text
uv run python -m compliance_mapper.api           # http://127.0.0.1:8000
uv run python -m compliance_mapper.api --host 127.0.0.1 --port 8001
```

Ctrl+C stops the server; the services (database connections) are closed on the way out.
Tests need none of this: `uv run pytest -q tests/test_api.py` uses fakes only.
