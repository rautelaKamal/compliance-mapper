# HTTP API (week 3)

Code: `compliance_mapper/api.py` (FastAPI). Tests: `tests/test_api.py`. Shared types:
`compliance_mapper/live_models.py`, contract in `docs/CONTRACTS.md` section 7.

One mapping: `POST /map` retrieves the top 10 OpenCRE topics for a rule, the LLM verifier
judges them, and the proposal waits for a human. This is the adopted step 6b (owner,
2026-12-09, after the final TEST run, `docs/TEST-RESULTS.md`): retrieval with the
fine-tuned bge-m3 of seed 1 (`compliance_mapper/live_model.py`), then step 5's verifier
(prompt v4), which also answers whether none of the candidates fits: the proposal's
`none_fit` (`true`: the verifier says none fits; `false`: at least one does; `null`: no
verifier answer, or a proposal made before this field existed). It is a suggestion like
the verdicts; the review UI shows `true` as a warning. Every proposal also says which
configuration made it: `embedding_model` (`"step6-seed1"`, the fine-tuned model, or
`"BAAI/bge-m3"`, the public base model that `LIVE_EMBEDDING=base` in `.env` switches to;
section "How to run") and `prompt_version` (`"v4"`); both are `null` on a proposal saved
before they existed, i.e. before step 6b went live. Auto-accept is off
(`config.LIVE_AUTO_ACCEPT_THRESHOLD` is `None`), so **every** mapping goes to the review
queue: `GET /review` lists it, `POST /review/{thread_id}` saves the decision.

Every endpoint except `GET /health` needs the API token (section "Authentication"). The
API listens on `127.0.0.1` by default; the token is required on every host all the same.

## Authentication

Owner decision D2 (2026-12-03, `docs/DEPLOY.md` section 5): one shared bearer token.

- **Header**: `Authorization: Bearer <token>`. The scheme name may be in any case
  (`bearer` works too); the token must match exactly.
- **Which endpoints**: `POST /map`, `GET /review`, `POST /review/{thread_id}` and
  `GET /topics/{cre_id}`. No token is needed for `GET /health` (a container healthcheck
  calls it), nor for FastAPI's schema pages `GET /docs`, `GET /redoc` and
  `GET /openapi.json`: they describe the code, which is public, and read no data (owner
  approved, 2026-12-03). The schema marks the four endpoints as needing an HTTP bearer
  token, so `/docs` has an "Authorize" button.
- **Refused**: no `Authorization` header, another scheme (e.g. `Basic`), no token after
  `Bearer`, or a wrong token. All four get the same answer, so it does not say which part
  was wrong, and it never contains a token:

  ```text
  HTTP 401
  www-authenticate: Bearer
  content-type: application/json
  {"detail":"missing or invalid API token"}
  ```

  The token is checked before the endpoint runs, so a refused request never reaches the
  workflow (no LLM call, no decision saved) and gets a 401 even if its body is invalid.
  Two refusals come before the token check because they happen while the body is read: a
  body over 64 KiB (413) and a body that is not JSON at all (422). Neither reaches the
  workflow either. This order was approved by the owner on 2026-12-03.
- **Where the token comes from**: `MAPPER_API_TOKEN` in this repo's `.env`, read with
  `compliance_mapper.env_file.read_key` like the LLM keys, **never** from the process
  environment. `python -m compliance_mapper.api` refuses to start, on any `--host`, when
  it is missing, empty, shorter than 32 characters, or not one word of printable ASCII
  (a header cannot carry anything else). Loopback is no exception: a Cloudflare tunnel
  reaches the API from this machine. The message names the variable and how to make a
  token, never a value, e.g.:

  ```text
  MAPPER_API_TOKEN must be at least 32 characters long; make one with python -c "import secrets; print(secrets.token_urlsafe(32))" and set it as MAPPER_API_TOKEN in this repo's .env
  ```

  `secrets.token_urlsafe(32)` gives 43 characters from 32 random bytes.
- **Who else needs it**: the review UI sends it from `MAPPER_API_TOKEN` in
  `ui/.env.local` (`ui/README.md`), and the remote MCP client from
  `COMPLIANCE_MAPPER_API_TOKEN` (`docs/MCP-REMOTE.md`). All must hold the same value.
- **Rotate it after a live session**: once the token has been used anywhere outside this
  machine (a tunnel demo, a deployed UI, someone's MCP client), make a new one, put it in
  `.env` and `ui/.env.local`, and restart the API and the UI. The old token stops working
  as soon as the API restarts.
- **Code**: `create_app(workflow, topic_lookup, api_token)` takes the token as an
  argument and raises `ValueError` for one it would refuse (above), so an app protected by
  an empty or weak token is never built. It is compared with `hmac.compare_digest` (on
  bytes), so the answer time does not show how much of a guess was right.

## Endpoints

All but `GET /health` need `Authorization: Bearer <token>` (section "Authentication").

| method and path | body | answer |
|---|---|---|
| `GET /health` | none | `{"status": "ok"}` (the process is up; database and LLM not checked); no token needed |
| `POST /map` | `{"query": "<rule>"}` | `{"status": "pending_review", "pending": PendingReview}`, or `{"status": "decided", "decision": SavedDecision}` once auto-accept exists |
| `GET /review` | none | `list[PendingReview]`, oldest first |
| `POST /review/{thread_id}` | `ReviewDecision` | `SavedDecision` |
| `GET /topics/{cre_id}` | none | `TopicDetail`; which section texts it shows: see "Section text shown by `GET /topics`" below |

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

### Section text shown by `GET /topics`

`TopicDetail.linked_sections` lists the sections experts linked to the topic. Each
section's `section_text` is filtered on the server (owner, 2026-12-03;
`compliance_mapper/restricted.py`, `shown_text`), so the UI and both MCP clients get the
same answer:

- the full text, only for the standards on a small allow-list (`FULL_TEXT_STANDARDS`: the
  standards whose licences were checked, listed in `NOTICE.md`);
- the title, for ISO 27001, Cloud Controls Matrix and ETSI, whose OpenCRE section text is
  the section's title (a text longer than `MAX_TITLE_CHARS` is treated as full text);
- `[text omitted: licence]` for any other standard, PCI DSS included, so the section
  appears as its id alone. OpenCRE gives PCI DSS no title, only full requirement text.

`section_id` and `hyperlink` are always returned. PCI DSS, CAPEC and DSOMM have no expert
links (`docs/opencre-data.md`), so today no topic lists their sections at all; the filter
also covers a standard added later.

FastAPI also serves `GET /docs` (interactive Swagger UI; the browser loads its scripts from
cdn.jsdelivr.net) and `GET /openapi.json` (the schema of every model above).

## Examples

The bodies below were printed by running the app on the **fake** workflow in
`tests/test_api.py` (re-wrapped for reading; the second `proposal` is shortened). The
topics, names and confidences are made up, not real results.

The token is read from `.env` into a shell variable that is not exported (so no program
started from the shell inherits it) and is never typed on the command line. If the value
is in quotes in `.env`, leave the quotes out of the header.

```bash
TOKEN=$(sed -n 's/^MAPPER_API_TOKEN=//p' .env)
curl -s -X POST http://127.0.0.1:8000/map -H "Authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' -d '{"query": "All admin logins need an OTP"}'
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
                          "none_fit": false,
                          "auto_accept_threshold": null, "auto_accepted": false,
                          "embedding_model": "step6-seed1", "prompt_version": "v4"},
             "created_at": "2026-12-03T12:00:00Z"}}
```

```bash
curl -s http://127.0.0.1:8000/review -H "Authorization: Bearer $TOKEN"
curl -s -X POST http://127.0.0.1:8000/review/thread-1 -H "Authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' \
  -d '{"action": "accept", "cre_ids": ["111-111"], "reviewer": "rev-1", "note": "ok"}'
```

```json
{"thread_id": "thread-1", "query": "All admin logins need an OTP", "action": "accept",
 "cre_ids": ["111-111"], "reviewer": "rev-1", "note": "ok",
 "proposal": {"...": "the proposal, as in the pending review"},
 "decided_at": "2026-12-03T12:00:00Z"}
```

```bash
curl -s http://127.0.0.1:8000/topics/111-111 -H "Authorization: Bearer $TOKEN"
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
| 401 | any endpoint but `GET /health`: no `Authorization` header, another scheme or a wrong token (section "Authentication"); the answer also has `WWW-Authenticate: Bearer` | `"missing or invalid API token"` |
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

The API first reads `MAPPER_API_TOKEN` from this repo's `.env` and stops if it is missing
or unusable (section "Authentication"), before anything else is built. The real services
are built by `compliance_mapper.live_wiring.build_live_services()`. It needs the
embedding model that `LIVE_EMBEDDING` in `.env` chooses, Postgres with the three
migrations applied and the live index built with that model, and a `GROQ_API_KEY` in this
repo's `.env`:

- `LIVE_EMBEDDING=finetuned`, or missing or empty (the default): step 6b, the adopted
  configuration. The fine-tuned model in `data/models/step6-seed1/` with seed 1's pinned
  weights, fetched with the owner's read token `HF_TOKEN` from `.env`.
- `LIVE_EMBEDDING=base`: the public `BAAI/bge-m3`, for a clone without that token. No
  token; its live index is built with `uv run python -m scripts.embed_topics --live`,
  which also downloads the model. With prompt v4 this is step 5's configuration (scored on
  DEV only). The service checks the model is in the local Hugging Face cache at start and
  loads it from there only, never from the Hub.

Any other value stops the start. The start-up line `[live] embedding: LIVE_EMBEDDING=...`
says which model is active. It uses Groq only; the live-only Gemini fallback is added only when `.env` also
says `LIVE_GEMINI_FALLBACK=on` (with a `GEMINI_API_KEY`), and the start-up line
`[live] LLM providers active: ...` names the providers in use. It refuses to start
while a shell variable could redirect the prompts or switch on LangSmith's global tracing;
live tracing is switched on in `.env` (`docs/TRACING.md`).

```bash
uv sync --extra embed --extra llm --extra api   # embedder, LLM clients, FastAPI/uvicorn
docker compose up -d --wait
uv run python -m scripts.migrate                # the mappings table and its 003 columns
# Fine-tuned (default, needs HF_TOKEN in .env): the model, then its live index
uv run python -m scripts.fetch_step6_model --seed 1
uv run python -m scripts.embed_topics --live --model-path data/models/step6-seed1 \
  --model-name step6-seed1                      # the live index: every standard's text
# Or base (no token): set LIVE_EMBEDDING=base in .env, then build its live index
uv run python -m scripts.embed_topics --live    # downloads BAAI/bge-m3 (public) once
python -c "import secrets; print(secrets.token_urlsafe(32))"   # paste as MAPPER_API_TOKEN in .env
uv run python -m compliance_mapper.api           # http://127.0.0.1:8000
uv run python -m compliance_mapper.api --host 127.0.0.1 --port 8001
```

Ctrl+C stops the server; the services (database connections) are closed on the way out.
Tests need none of this: `uv run pytest -q tests/test_api.py` uses fakes only.
