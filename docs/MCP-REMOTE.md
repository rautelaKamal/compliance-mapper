# Remote MCP server (thin client of the deployed API)

Code: `compliance_mapper/mcp_remote.py`. Tests: `tests/test_mcp_remote.py`.

This is an MCP server for people who want the compliance-mapper tools in Claude Desktop,
Claude Code or another MCP client **without** running the service themselves. It runs on
your machine as a small local process. Each tool call becomes one HTTPS request to the
deployed compliance-mapper HTTP API ([`docs/API.md`](API.md)). The embedding model, the
database and the LLM keys all stay on the deployed service.

| | in-process server (`mcp_server.py`, README "MCP server") | remote server (`mcp_remote.py`, this page) |
|---|---|---|
| runs the search, model, database, LLM | on your machine | on the deployed service |
| you need | Docker Postgres, the data, the live index, the fine-tuned model (private weights, `HF_TOKEN`) or the public base model (`LIVE_EMBEDDING=base`), a Groq key | `uv` and a clone of this repo |
| tools | `map_control`, `get_topic` | the same two, same names, descriptions and result shapes |

**Not published yet.** The remote server is not on PyPI or any MCP registry. For now you
run it from a clone of this repo. Whether and how to publish it is the project owner's
decision, once the API is deployed.

## What you need

- [`uv`](https://docs.astral.sh/uv/) and a clone of this repo;
- the base URL of the API, e.g. `https://<api-host>`: during a live session, the
  `https://<random-words>.trycloudflare.com` address the owner sends you
  (`docs/RUNBOOK.md`), where `/map` and `/topics/...` live;
- the API token, sent to you separately.

You do **not** need Docker, Postgres, the embedding model or any LLM key. The commands
below run the server with `uv run --extra api`: the `api` extra holds the `mcp` SDK. Its
dependencies, and the project's default ones, include no torch and no
sentence-transformers, so nothing downloads a model. The first start installs them;
later starts reuse them.

Check that it starts (this prints the options and contacts nothing):

```bash
uv --directory /path/to/compliance-mapper run --extra api \
  python -m compliance_mapper.mcp_remote --help
```

## Settings

| setting | flag | environment variable | default |
|---|---|---|---|
| API base URL (**required**) | `--api-url` | `COMPLIANCE_MAPPER_API_URL` | none |
| bearer token (the API needs it) | none, environment only | `COMPLIANCE_MAPPER_API_TOKEN` | none: no `Authorization` header, so the API answers 401 |
| review UI URL (optional) | `--ui-url` | `COMPLIANCE_MAPPER_UI_URL` | none |
| time limit for `map_control` (`POST /map`) | `--map-timeout` | none | 180 s |
| time limit for `get_topic` (`GET /topics/{cre_id}`) | `--topic-timeout` | none | 30 s |

- A flag wins over its environment variable. A blank value counts as unset.
- The URLs must use `https://`. Plain `http://` is accepted only for `localhost`,
  `127.0.0.1` and `[::1]` (an API running on your own machine). A user name or password
  in the URL, a `?query` or a `#fragment` are refused. A trailing `/` is dropped.
- The token is read only from the environment, never from a command-line flag. (Setting
  that environment variable can still put it in a command line, such as `claude mcp add
  -e ...`; see below for how to keep it out of shell history.) When it is set, every request carries `Authorization: Bearer <token>`. It is never
  printed or logged: the one start-up line on stderr says only `token set` or
  `token not set`. The API requires it: every endpoint the tools call (`POST /map`,
  `GET /topics/{cre_id}`) answers 401 without the right token ([`docs/API.md`](API.md),
  "Authentication"). Ask whoever runs the deployed service for it; it is that service's
  `MAPPER_API_TOKEN`. This client still starts without one (its code treats the token as
  optional), but then every tool call fails with the 401 error below.
- With a review UI URL set, each mapping's `review_note` also points to the UI.

If the URL is missing or not allowed, the server stops at once with a message on stderr,
e.g. `no API URL: pass --api-url or set COMPLIANCE_MAPPER_API_URL`.

## Register it with an MCP client

In the examples, `/path/to/compliance-mapper` is the absolute path of your clone and
`https://<api-host>` stands for the deployed API's URL. The client starts the
server as a local process and talks to it over stdio. The server writes only MCP messages
to stdout (a test checks this over real stdio).

**Claude Desktop**: open Settings… from the Claude menu, then Developer → Edit Config, as
described in the README "MCP server" section. Add the server under `mcpServers`, with the
settings in `env`:

```json
{
  "mcpServers": {
    "compliance-mapper": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/compliance-mapper",
        "run",
        "--extra",
        "api",
        "python",
        "-m",
        "compliance_mapper.mcp_remote"
      ],
      "env": {
        "COMPLIANCE_MAPPER_API_URL": "https://<api-host>",
        "COMPLIANCE_MAPPER_API_TOKEN": "<the token you were given>"
      }
    }
  }
}
```

The API needs the token. That file stores it in plain text, so treat it like a password;
when the service's token is rotated, put the new one there. Then quit Claude Desktop
completely and start it again. If `uv` is not found, put its full path (from `which uv`)
in `command`. If you also run the in-process server, give each entry its own name.

**Claude Code**: Claude's own options go before the server name, `-e KEY=value` after it,
and the server command after `--`:

```bash
claude mcp add --transport stdio compliance-mapper \
  -e COMPLIANCE_MAPPER_API_URL=https://<api-host> \
  -e COMPLIANCE_MAPPER_API_TOKEN="$TOKEN" \
  -- uv --directory /path/to/compliance-mapper run --extra api \
  python -m compliance_mapper.mcp_remote
```

The API needs the `-e COMPLIANCE_MAPPER_API_TOKEN=...` line. Read the token first with
`read -rs TOKEN` (it is then neither shown nor written to shell history) and `unset TOKEN`
afterwards; never type the token itself into the command. Claude Code stores the value in
its MCP configuration: treat that like a password. Add
`--scope user` before the name to have the server in every project. Check it with
`claude mcp list`, or `/mcp` inside Claude Code.

Sources: the Claude Desktop config and the `uv --directory` form as in the README "MCP
server" section and its sources. The `env` object of a Claude Desktop server entry is
what the `mcp` SDK's own installer writes (`mcp/cli/claude.py` in the installed
`mcp==2.3.0`). The Claude Code syntax is from `claude mcp add --help` (Claude Code
2.1.309): `-e, --env <env...>` and the example
`claude mcp add my-server -e API_KEY=xxx -- npx my-mcp-server`.

## The tools

The tool names, titles, descriptions, hints and result types are imported from
`mcp_server.py`, not copied, and a test checks that the two servers list identical tools.
See the README "MCP server" table for what each returns.

- `map_control(text)` sends `POST {api_url}/map` with `{"query": text}`. A blank text or
  one over 4000 characters is refused before any request, with the in-process server's
  error. The answer is the same `MapControlResult`: `thread_id`, `status`, `review_note`,
  the candidate topics in their final order, the verifier (or `verifier_error`),
  `none_fit` (true: the verifier says none of the topics fits; the review note then says
  so first), `accepted_cre_ids`, and which embedding model and prompt made the mapping
  (`embedding_model`, `prompt_version`).
- `get_topic(cre_id)` sends `GET {api_url}/topics/{cre_id}`. The id is URL-encoded, so it
  is always one path segment. The API's own "no topic with id ..." 404 gives the
  in-process error:
  `No OpenCRE topic with cre_id '<id>'. Use a cre_id returned by map_control ...`.

## Every mapping is an unreviewed suggestion

`map_control` only **proposes** topics. A human must accept, reject or correct each
mapping before it counts, and this MCP server cannot review. The `review_note` of a
pending mapping says so (the in-process wording, word for word) and adds where to review:

```text
UNREVIEWED SUGGESTIONS, not a decision: ... Review it on the deployed API:
POST https://<api-host>/review/<thread_id>.
```

With a UI URL set, the note names the review UI first. The body of `POST /review/...` is
a `ReviewDecision` ([`docs/API.md`](API.md)). An `auto_accepted` mapping (only possible
once the service sets an auto-accept threshold; it has none today) keeps the in-process
note: accepted by the machine, not reviewed by a human.

## It spends the deployed service's free LLM quota

Each `map_control` call adds an item to the deployed service's review queue and makes LLM
calls there (the verifier judges the top 10 topics). They run on the service's free-tier
LLM keys ([`docs/API.md`](API.md): Groq only, unless the service's owner switched on the
Gemini fallback), shared by
everyone who uses that service. So do not call it twice for the same rule, and do not
loop over it in bulk. `get_topic` makes no LLM call; it only reads the database.

## Time limits

- `map_control`: **180 s**. After a start the first mapping loads the embedding model
  (step 6b's fine-tuned bge-m3, README "MCP server") before the LLM verifier runs, and on
  a slow host that can take a minute or two. Later mappings take seconds. Raise it with `--map-timeout` if
  your host is slower.
- `get_topic`: **30 s**. It reads only the database.
- A free-tier host that went to sleep may need longer to start than either limit. Then
  the tool says it timed out; wait a minute and try again.
- After a `map_control` timeout the service may still finish the mapping and queue it.
  The error says so: look in the review queue (`GET /review` on the API) before sending
  the same rule again.
- Your MCP client may have its own limit on how long a tool call may take. It applies on
  top of these (not checked for each client).

## Errors

Every failure comes back as a tool error the model can read, never a Python traceback:

| what happened | the tool error says |
|---|---|
| nothing answers (refused connection, unknown host, TLS failure) | `Could not reach the compliance-mapper API for GET https://.../topics/... (connection refused). Check --api-url or COMPLIANCE_MAPPER_API_URL, and that the service is running.` |
| no answer within the time limit | `The compliance-mapper API did not answer POST https://.../map within 180 seconds. ...` (plus the review-queue hint for `map_control`) |
| 401 or 403 | `refused access (HTTP 401: <detail>). Check COMPLIANCE_MAPPER_API_TOKEN.` (never the token). The API's 401 detail is `missing or invalid API token`: the token is unset, wrong, or was rotated |
| 404 on `/map`, or a 404 on `/topics/...` that is not the API's "no topic with id" | `has no such endpoint (HTTP 404: Not Found). Check that COMPLIANCE_MAPPER_API_URL is the API's base URL.` |
| other 4xx, e.g. 422 | `rejected the request (HTTP 422: body.query: String should have at least 1 character)`: a 422 list becomes `where: message` items, without the rejected input |
| 5xx | `failed (HTTP 500: internal server error). Try again later.` |
| a redirect (3xx) | `answered with a redirect (HTTP 301: Moved Permanently), which this MCP server does not follow. Set COMPLIANCE_MAPPER_API_URL to the API's final https address.` |
| a success answer that is not the shape in `docs/API.md` | `The answer to POST /map is not what this MCP server expects. ...` |

Only the JSON `detail` of an error answer is shown, cut to 300 characters. The rest of
the body, or a body that is not JSON (e.g. a proxy's HTML error page), is never passed
on; the status name stands in for it. Redirects are not followed because Python's
`urllib` would copy every header, the token included, to the new address, which can be
another host, and would turn a `POST /map` redirected with 301, 302 or 303 into a `GET`.

## Try it against a local API

Run the API on your own machine ([`docs/API.md`](API.md), "How to run"), then point the
remote server at it (plain http is allowed for localhost). Give it the `MAPPER_API_TOKEN`
from this repo's `.env` as `COMPLIANCE_MAPPER_API_TOKEN`; without it every tool call gets
the 401 error above.

```bash
COMPLIANCE_MAPPER_API_TOKEN="$(sed -n 's/^MAPPER_API_TOKEN=//p' .env)" \
  uv run --extra api python -m compliance_mapper.mcp_remote --api-url http://127.0.0.1:8000
```

## Tests

```bash
uv run pytest -q tests/test_mcp_remote.py
```

The tests start a tiny fake API (`http.server`) on `127.0.0.1` in a background thread,
with canned answers: pending, auto-accepted, 404, a 422 list, 500, 502 HTML, 401, a
redirect, wrong shapes and slow answers. It records each request it gets: method, path,
body, `Content-Type` and `Authorization`. The tools are called through the SDK's own
client, in process and once over real stdio as a subprocess. Nothing reaches the
internet. A test also checks, in a fresh interpreter, that importing
`compliance_mapper.mcp_remote` loads none of `live_wiring`, `live`, `workflow`, `db`,
`sentence_transformers`, `torch` or `psycopg`.
