# Runbook: demo video and short live sessions

Deploy baseline (owner decision D1, 2026-12-03): **a recorded demo video, plus the laptop
behind a Cloudflare Quick Tunnel for short live sessions.** Nothing runs on a cloud host.
Postgres stays in local Docker. Written by hand on 2026-12-03. Every number here is quoted
from the repo file or web page named next to it; none was measured for this page.

| piece | where it runs | who can reach it |
|---|---|---|
| Postgres + pgvector (`db`) | Docker on the laptop, `localhost:5433` | this laptop |
| API (`api`, compose profile `api`) | Docker on the laptop, `127.0.0.1:8000` | this laptop, **and** whoever has the tunnel URL **and** the token |
| review UI (`ui/`) | the laptop, `http://127.0.0.1:3000` | this laptop only; others see it by screen share |
| Quick Tunnel (`cloudflared`) | the laptop | forwards a `trycloudflare.com` address to the API only |

Rules for every session:

- Tunnel **the API only** (port 8000). **Never tunnel the UI** (port 3000): its server
  holds the token and it has no login (`ui/README.md`, "No login yet").
- Every API endpoint except `GET /health` needs `Authorization: Bearer <token>`
  (decision D2). Cloudflare: "Anyone with the URL can access your local service."
- Keys reach the container only through the repo's `.env`, which compose mounts read-only
  (`docker-compose.yml`). Never pass a key with `-e`: the container ignores keys from the
  environment (decision D3, `docs/DOCKER.md` "Keys").
- No live session while a scored run is using Groq (section 2.1).
- Never run `docker compose down -v`: it deletes the database (`docs/DOCKER.md`).

## 1. One-time setup

1. Install `cloudflared` (Cloudflare's downloads page, macOS):

   ```bash
   brew install cloudflared
   ```

   No Cloudflare account is needed for a Quick Tunnel ("You do not need a Cloudflare
   account or domain.").

2. Make the API token (at least 32 characters):

   ```bash
   uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```

3. In a code editor, add the printed value to **two** files (both are gitignored: `.env`
   by the root `.gitignore`, `ui/.env.local` by `ui/.gitignore`):
   - the repo's `.env`: a line `MAPPER_API_TOKEN=<your-token>` (the API reads it only from
     this file);
   - `ui/.env.local`: the same line, same value (the UI's server reads it from there).

   Then close that terminal window, so the token is not left in its scrollback.
   Never `export MAPPER_API_TOKEN` in a shell: Next.js reads `process.env` before
   `.env.local`, so a shell value would win (Next.js "Environment Variable Load Order").

4. Build the API image (heavy, `docs/DOCKER.md`):

   ```bash
   docker compose build api
   ```

   The live service runs step 6b (owner, 2026-12-09): its embedding model is the
   fine-tuned bge-m3 of seed 1, whose weights are private. Fetch it once on the host
   (the read token `HF_TOKEN` comes only from `.env`; every file's SHA-256 is checked),
   then build the live index with it (on the host: 10.8 s to load the model and 67.2 s
   to embed, `results/embed_step6-seed1_live-all-standards.json`; `docs/DOCKER.md`):

   ```bash
   uv run python -m scripts.fetch_step6_model --seed 1
   uv run python -m scripts.embed_topics --live \
     --model-path data/models/step6-seed1 --model-name step6-seed1
   ```

   Compose mounts `data/models/` read-only into the container: if that folder is
   missing, `run` and `up` fail at once; if it holds another model, the API stops at
   start and says how to fetch seed 1 again. Leave `LIVE_EMBEDDING` empty (or
   `finetuned`) in `.env`: the container runs the fine-tuned model only and stops at
   start with `LIVE_EMBEDDING=base` (`docs/DOCKER.md`).

   Apply any missing migration (safe to repeat; a database set up before 2026-12-09
   still needs `003_mapping_provenance.sql`, and the API refuses to start without it):
   `docker compose run --rm api python -m scripts.migrate` (`docs/DOCKER.md`).

5. Build the UI (Node 22, `ui/README.md`):

   ```bash
   cd ui && npm ci && npm run build
   ```

## 2. Before a live session

### 2.1 Checks

1. **No scored run is using Groq.** The Groq limits are per organization, so a session and
   a scored run share one daily quota, and a scored run stops on a per-day 429
   (`docs/DEPLOY.md` D7). The scored Groq calls come from `scripts.verify_candidates`.
   This must print nothing:

   ```bash
   pgrep -lf scripts.verify_candidates
   ```

   If it prints a line, do not start the session. Also plan no scored run during it.
2. **Quota.** One mapping costs about 1,800 Groq tokens; the free plan allows about
   **111 mappings per day for the whole organization (scored runs included)** and 4 per
   minute (`docs/DEPLOY.md` section 2, printed by `scripts.token_budget`). The warm-up
   in 2.4 is one of them. Agree a small number of mappings with the participant.
3. **Power and sleep.** Mac on the charger, lid open (closed lid on battery = sleep).
   In a separate terminal tab, keep this running for the whole session (Ctrl+C ends it):

   ```bash
   caffeinate -dis
   ```

   `-d` keeps the display on, `-i` prevents idle sleep, `-s` prevents system sleep on AC
   power (`man caffeinate`).
4. **Memory.** Docker Desktop running, heavy apps closed. Stop any API started on the host
   with `uv run python -m compliance_mapper.api` (same port 8000) and any in-process MCP
   server: on an 8 GB machine, map from one process at a time (`README.md`, "MCP server").

### 2.2 Start Postgres and the API

```bash
docker compose --profile api up -d --wait
curl -s http://127.0.0.1:8000/health
```

Expect `{"status":"ok"}` (`docs/API.md`). Then check the start-up log:

```bash
docker compose --profile api logs api | grep '\[live\]'
```

Expect `[live] Gemini fallback: off (LIVE_GEMINI_FALLBACK is not 'on' in .env)`,
`[live] fine-tuned embedding model checked: /app/data/models/step6-seed1 (pinned SHA-256
and manifest match)`, `[live] embedding: LIVE_EMBEDDING=finetuned -> step6-seed1, step
6b's fine-tuned bge-m3 (seed 1), the adopted configuration`, `[live] embedding model:
step6-seed1; verifier prompt: v4`,
`[live] LLM providers active: groq; models in order: ['groq/openai/gpt-oss-120b'];
tracing: False` and `auto-accept threshold: None (None: all reviewed)`
(`compliance_mapper/live_wiring.py`). If `gemini` is among the active providers or
tracing is `True`, participants' rules would also go to Google's free tier or to
LangSmith (`docs/DEPLOY.md` D4, D5): stop, set `LIVE_GEMINI_FALLBACK` and
`LIVE_TRACING` to off (or empty) in `.env`, and restart (decision 2).

Check the token (`read -rs` keeps it off the screen and out of shell history, as in
`docs/DEPLOY.md` 4.1):

```bash
read -rs TOKEN   # paste the token, press Enter
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/review                              # 401
curl -s -o /dev/null -w '%{http_code}\n' -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8000/review  # 200
```

### 2.3 Start the UI (laptop only)

```bash
cd ui && npm start
```

Open **http://127.0.0.1:3000**. `next start` alone listens on `0.0.0.0` (Next.js CLI docs;
the installed `next` 16.4.6 help text says the same), which would let other devices on the
same Wi-Fi open the UI, and it holds the token and has no login. So the `start` and `dev`
scripts in `ui/package.json` pass `-H 127.0.0.1`: the UI listens on this machine only.

### 2.4 Warm up the model (one mapping, locally)

In the UI, map `All admin logins need an OTP` and wait for the candidates. The first
`POST /map` after a container start loads the fine-tuned embedding model from the mounted
folder (`docs/DOCKER.md`, "The first `POST /map` is slow"). Doing it here, not through the tunnel, keeps the slow request away
from Cloudflare's response timeout (section 5). It adds one item to the review queue.

### 2.5 Start the Quick Tunnel

In its own terminal tab (Cloudflare's command, pointed at the API's published address):

```bash
cloudflared tunnel --url http://127.0.0.1:8000
```

`cloudflared` prints a `trycloudflare.com` address. Copy the whole `https://...` address
from that terminal. It is new every run ("The hostname changes each time you create a
Quick Tunnel.") and dies with the process ("The URL stops working when you stop the
`cloudflared` process.").

### 2.6 Test the tunnel

```bash
TUNNEL=https://<random-words>.trycloudflare.com   # the address cloudflared printed
curl -s "$TUNNEL/health"                           # {"status":"ok"}, no token needed
curl -s "$TUNNEL/review"                           # 401 {"detail": "missing or invalid API token"}
curl -s -o /dev/null -w '%{http_code}\n' -H "Authorization: Bearer $TOKEN" "$TUNNEL/review"  # 200
```

## 3. During the session

### 3.1 What to send the participant

- the tunnel URL and the token, in two separate private messages (not a group chat, not a
  recorded meeting chat);
- do not paste confidential text: rules go to Groq ("retained for up to 30 days",
  `docs/DEPLOY.md` section 2) and stay in the local `mappings` table;
- the agreed number of mappings (2.1). The token also allows `POST /review` (decision 4).

### 3.2 What the participant can do

With curl (the token is read once, so it is not in their shell history):

```bash
read -rs TOKEN   # paste the token, press Enter
API=https://<random-words>.trycloudflare.com
curl -s -X POST "$API/map" -H 'content-type: application/json' \
  -H "Authorization: Bearer $TOKEN" -d '{"query": "All admin logins need an OTP"}'
curl -s "$API/topics/616-305" -H "Authorization: Bearer $TOKEN"
```

`POST /map` answers `{"status": "pending_review", "pending": {...}}` with the candidates,
verdicts and confidences (`docs/API.md`). If Groq answers 429, the mapping still comes
back, in retriever order, with `verifier_error` set (`docs/DEPLOY.md` section 2).

With the MCP thin client (a clone of the repo and `uv`; `docs/MCP-REMOTE.md`), e.g. in
Claude Code:

```bash
read -rs TOKEN   # paste the token, press Enter: it is not shown and not in shell history
claude mcp add --transport stdio compliance-mapper \
  -e COMPLIANCE_MAPPER_API_URL=https://<random-words>.trycloudflare.com \
  -e COMPLIANCE_MAPPER_API_TOKEN="$TOKEN" \
  -- uv --directory /path/to/compliance-mapper run --extra api \
  python -m compliance_mapper.mcp_remote
unset TOKEN
```

Claude Code keeps the value in its MCP configuration, so remove the entry after the
session (section 4).

The client stores the token in its config. After the session the participant removes it
with `claude mcp remove compliance-mapper` (Claude Code MCP docs). The URL changes every
session, so a new session needs a new registration.

### 3.3 What the participant sees by screen share

Share only the browser window with the UI, never a terminal. Open
http://127.0.0.1:3000/review: their mapping is in the queue (oldest first). Open it, show
the candidates with verdict, confidence and retriever rank, then accept, reject or correct
it with a reviewer name; the saved decision replaces the form (`ui/README.md`). Watch
requests, if needed, off screen: `docker compose --profile api logs -f api`.

## 4. After the session

1. Stop the tunnel: Ctrl+C in its tab. Check that `curl -s "$TUNNEL/health"` no longer
   answers `{"status":"ok"}`.
2. Stop the UI: Ctrl+C in its tab.
3. Stop the API container (the database keeps running; volumes are kept):

   ```bash
   docker compose --profile api stop api
   ```

   Never `docker compose down -v`.
4. Rotate the token: make a new one (1, step 2) and replace the value in **both** `.env`
   and `ui/.env.local`. Close the terminal window that printed it.
5. On the next start, recreate the API container once, so it reads the new `.env`, then
   restart the UI and check that the old token gets 401:

   ```bash
   docker compose --profile api up -d --wait --force-recreate api
   cd ui && npm start
   ```

   (`--force-recreate`: "Recreate containers even if their configuration and image haven't
   changed", Docker docs. `docker compose restart` does not pick up config changes.)
6. Stop `caffeinate` (Ctrl+C). Decide or reject the session's items in the review queue.
7. Ask the participant to delete the token and their MCP registration.

## 5. Known limits

| limit | detail | source |
|---|---|---|
| Quick Tunnel purpose | "Quick Tunnels are for testing and development." | Cloudflare, Quick Tunnels |
| uptime | "Quick Tunnels have no uptime guarantee." Up only while the laptop is on, awake and online | Cloudflare, Quick Tunnels |
| in-flight requests | "Each Quick Tunnel supports up to 200 in-flight requests. Additional requests return a `429` response." | Cloudflare, Quick Tunnels |
| SSE | "Quick Tunnels do not support Server-Sent Events (SSE)." The API uses none: every endpoint answers with one JSON body | Cloudflare, Quick Tunnels; `docs/API.md` |
| URL | changes on every run; stops working when `cloudflared` stops | Cloudflare, Quick Tunnels |
| email gate | `--allowed-mail` needs "an interactive browser session" and "does not support non-interactive clients", so it cannot protect an API called by curl or the MCP client; the bearer token does that | Cloudflare, Quick Tunnels |
| response timeout | Cloudflare's error 524: the origin sent no response "before the default 125 seconds" (the current page has no 100-second figure). Proxy Read Timeout 125 s, configurable "for Enterprise zones" only. Whether it applies to a Quick Tunnel: the pages do not say (**not verified**); plan as if it does | Cloudflare, error 524; connection limits |
| slow `/map` | a mapping runs retrieval plus an LLM call; the first one after a container start also loads the model (2.4). Loading the fine-tuned model took 10.8 s on the host (MPS, `model_load_seconds` in `results/embed_step6-seed1_live-all-standards.json`) and 65.7 s in the container (CPU, fp32; `docs/DOCKER.md`, 2026-12-09 check), so warm up before opening the tunnel | `docs/DEPLOY.md` D6; `docs/DOCKER.md` |
| after a timeout | the MCP client waits 180 s, longer than Cloudflare's 125 s. After a 524 or a timeout, look in the review queue before sending the same rule again: the service may still finish and queue it | `docs/MCP-REMOTE.md` |
| memory | 8 GB laptop. In the container the model runs on the CPU in fp32 (peak 3.2 GB when loaded, `docs/DOCKER.md`); `db` and `api` with the model loaded must fit in Docker Desktop's VM limit (4.1 GB on 2026-12-09; Settings, Resources). `docker stats` shows each container's memory. Not measured with UI, browser and recording added | `CLAUDE.md`; `docs/DOCKER.md` |
| Groq quota | about 111 mappings a day for the whole organization, 4 a minute, shared with scored runs | `docs/DEPLOY.md` section 2 |

## 6. Demo video

The video needs no tunnel: record against the local UI. Each take of a mapping spends
Groq quota like a live session, so the 2.1 checks apply. Rehearse with few mappings.

### 6.1 Shot list (keep it short)

1. The README's opening lines and its week-2 results table (the project measures itself).
2. UI, Map a control: type `All admin logins need an OTP`, press map.
3. The candidates in final order: name, topic id, verdict, confidence, retriever rank, the
   verifier used, and the "unreviewed suggestion" note.
4. Optional: "Show" one candidate's linked sections; point at NIST 800-53 or CWE ones
   (decision 1: ISO 27001 titles on screen are acceptable; other standards: item 8).
5. The review form: reviewer name `demo-reviewer`, accept one candidate (or correct with a
   topic id), a short note, save.
6. The saved decision; then the Review queue page without that item.
7. Optional: an MCP client calling `map_control` against the local API
   (`COMPLIANCE_MAPPER_API_URL=http://127.0.0.1:8000`, allowed for localhost,
   `docs/MCP-REMOTE.md`), showing its "UNREVIEWED SUGGESTIONS" review note.

### 6.2 Record on macOS (Apple, "Take screenshots or screen recordings on Mac")

1. Press Shift-Command-5 to open Screenshot.
2. Click "Record the entire screen", or "Record a portion of the screen" (drag the frame
   around the browser window), or "Record a window".
3. Options: under Microphone pick a microphone or None; under "Save to" pick a folder;
   "Show Mouse Pointer" if wanted.
4. Click Record. To stop, click the Stop Recording button in the menu bar. The file is a
   `.mov` named "Screen Recording" plus the date and time.

### 6.3 Privacy checklist (video and screen share)

- [ ] `.env` and `ui/.env.local` are not open anywhere on screen; nothing `cat`s them.
- [ ] The token appears only as `<your-token>` or `$TOKEN` (`read -rs`); no tunnel URL.
- [ ] A fresh terminal window (no scrollback, no Up-arrow history); its prompt shows your
      user and computer name, so prefer recording a portion or a window.
- [ ] A browser window with only the UI tab: no other tabs, bookmarks or autofill.
- [ ] Notifications off: Control Center, Focus, turn on a Focus (Apple, "Turn a Focus on or
      off on Mac"). Desktop and Dock show nothing private.
- [ ] Reviewer name is a role, not a person; only the sample rule or public rules.
- [ ] Watch the whole recording before sharing it.

## 7. Owner decisions

Items 1, 2 and 8 were decided on 2026-12-03; items 3 to 7 are still open.

1. **Licensed standards on screen: decided for ISO 27001 (owner, 2026-12-03).** Use NIST
   800-53 and CWE examples in the video and in live sessions. ISO 27001 titles that appear
   on screen are acceptable. Their text is still never committed to the repo
   (`compliance_mapper/restricted.py`, `NOTICE.md`). Other standards on screen: item 8.
2. **Gemini fallback and tracing in live sessions: decided (owner, 2026-12-03).** Live
   sessions use Groq only. The Gemini fallback is off unless `.env` says
   `LIVE_GEMINI_FALLBACK=on`, which is meant for the owner's local testing; a
   `GEMINI_API_KEY` alone does not switch it on. Tracing is off unless
   `LIVE_TRACING=on`. The start-up log names the active providers, and step 2.2
   checks both.
3. **"For testing and development."** Whether a portfolio live session fits Cloudflare's
   description of Quick Tunnels.
4. **One shared token = full access**, including `POST /review/{id}` (saving decisions).
   Whether participants may review, or only map and watch.
5. **Participants' data** stays in the local `mappings` table: keep, export or delete.
6. **Where the video is published** (public or unlisted), given item 5.
7. **Quota per session**, while the final TEST run (scored once, at the end) needs Groq.
8. **Other standards' text on screen: decided (owner, 2026-12-03).** For ISO 27001,
   Cloud Controls Matrix, ETSI and PCI DSS the service shows only the section id and
   title, never full text; full text only for a small allow-list of standards whose
   licences were checked. OpenCRE gives PCI DSS no title, so its sections show the id
   alone (`docs/API.md`, "Section text shown by `GET /topics`").

## 8. Sources (all read on 2026-12-03)

- Cloudflare, Quick Tunnels (page `dateModified` 2026-09-30):
  <https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/do-more-with-tunnels/trycloudflare/>
- Cloudflare, `cloudflared` downloads (macOS: `brew install cloudflared`):
  <https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/downloads/>
- Cloudflare, error 524 (`dateModified` 2026-07-23):
  <https://developers.cloudflare.com/support/troubleshooting/http-status-codes/cloudflare-5xx-errors/error-524/>
- Cloudflare, connection limits (`dateModified` 2026-11-13):
  <https://developers.cloudflare.com/fundamentals/reference/connection-limits/>
- Apple, Take screenshots or screen recordings on Mac:
  <https://support.apple.com/guide/mac-help/take-screenshots-or-screen-recordings-mh26782/mac>
- Apple, Turn a Focus on or off on Mac:
  <https://support.apple.com/guide/mac-help/turn-a-focus-on-or-off-mchl999b7c1a/mac>
- Docker, `docker compose` `up` (`--force-recreate`, `--wait`), `stop`, `restart`:
  <https://docs.docker.com/reference/cli/docker/compose/up/> (and `.../stop/`, `.../restart/`)
- Next.js, `next` CLI (`next start -H`, default `0.0.0.0`; `--` with `npm run`):
  <https://nextjs.org/docs/app/api-reference/cli/next>; environment variables (load order):
  <https://nextjs.org/docs/app/guides/environment-variables>
- Claude Code MCP docs (`claude mcp remove`): <https://code.claude.com/docs/en/mcp>
- Local manual pages on the Mac: `man caffeinate`, `man pgrep`.
- This repo: `docs/DEPLOY.md`, `docs/DOCKER.md`, `docs/API.md`, `docs/MCP-REMOTE.md`,
  `ui/README.md`, `README.md`, `docker-compose.yml`, `compliance_mapper/live_wiring.py`,
  `compliance_mapper/restricted.py`, the installed `ui/node_modules/next/dist/bin/next`.

## 9. What was checked, and what is not verified

Checked on 2026-12-03:

- Building the image and step 2.2 (start, `/health`, the token check). The token (D2) is
  implemented and tested (`tests/test_api.py`, `ui/tests/`). In the container, with a
  throwaway token: `/health` 200; data endpoints 401 without a token, with a wrong one or
  with a non-Bearer scheme, 200 with the right one. Again with the owner's real token from
  `.env`, both as the container and as `uv run python -m compliance_mapper.api`: the same
  answers, and the token was in neither log nor in `docker inspect`. A script read both
  files with the repo's own `.env` parser and printed only yes or no: the token in
  `ui/.env.local` is the same.
- `/docs`, `/redoc` and `/openapi.json` stay public (they describe the code and read no
  data; approved by the owner on 2026-12-03, `docs/API.md`).

Not run: `cloudflared`, the UI build, a whole session. Not verified:

- The exact text `cloudflared` prints around the URL; how long the URL takes to answer.
- Whether Cloudflare's 125-second Proxy Read Timeout (error 524) applies to Quick Tunnels,
  and whether the API still finishes and queues a mapping after a 524.
- Quick Tunnel cost (not stated), and any rate limit besides the 200 in-flight requests.
- Whether a stopped container started again without `--force-recreate` sees an edited
  `.env` (a single-file bind mount).
- The time and memory of the first `POST /map` in the container (CPU, fp32, download), and
  whether it fits under 125 s.
- Memory with `db`, `api`, the UI, a browser and a screen recording on the 8 GB laptop.
- The MCP thin client through a Quick Tunnel (not tried).
