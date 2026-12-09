# Deployment plan (week 4): written, NOT deployed

Status: **plan only. Nothing is deployed, no account or project was created.** The owner
says "go" before any step in section 4 is run.

The owner's spec: backend on a Hugging Face Space (Docker, CPU), Postgres + pgvector on
Neon, UI on Vercel, keys as platform secrets, no credit card.

> **Owner decisions, 2026-12-03 (they replace the spec above):**
> - **D1: no cloud host.** The baseline is a recorded demo video plus the laptop behind a
>   Cloudflare Quick Tunnel for short live sessions; the steps are in
>   [RUNBOOK.md](RUNBOOK.md). Sections 4.1 to 4.5 (Neon, Space, Vercel) are kept as
>   background only and are not to be run. A hosted bge-m3 for query embeddings, which
>   could make a free host possible, was researched and is **parked**: researched, not
>   built (section 9). Any build needs the owner's proof first (100 DEV queries: cosine
>   >= 0.99 to the local embeddings and the same top 10 for >= 98% of them).
> - **D2: yes.** The API requires `Authorization: Bearer <MAPPER_API_TOKEN>` on every
>   endpoint except `GET /health`, tunnel included (docs/API.md).
> - **D3: no.** Keys and the token reach the container only through the mounted `.env`;
>   `docker/entrypoint.sh` copies nothing from environment variables (docs/DOCKER.md).
> - **D4: Groq only in live sessions.** The Gemini fallback is off unless `.env` says
>   `LIVE_GEMINI_FALLBACK=on` (local testing); the start-up log names the active
>   providers.
> - **D8: what `GET /topics` shows.** Full section text only for allow-listed
>   standards; ISO 27001, CCM and ETSI: id and title; PCI DSS and any other: id only.

> **Owner decision, 2026-12-09 (after the final TEST run):** the live service runs step
> 6b, whose embedding model is the fine-tuned bge-m3 of seed 1 (private weights). Where
> this page says the API downloads `BAAI/bge-m3` on the first `POST /map`, read: the API
> loads seed 1 from `data/models/step6-seed1/`, fetched once on the host with the read
> token `HF_TOKEN` from `.env` and mounted read-only into the container
> (docs/DOCKER.md); the container downloads no model. A hosted query embedder (section 9)
> would now have to serve those private weights, not public `BAAI/bge-m3`. The live
> index rows the API reads are now `live:all-standards` under model `step6-seed1`, so the
> copy in section 4.3 (base-model rows only) would leave an API that refuses to start;
> the model load times below (89 s) are the base model's. The CI eval gate stays on base
> `BAAI/bge-m3` (docs/EVAL-GATE.md).

Every provider fact below was read on the provider's own page on **2026-12-03** (IST),
with the URL next to it. Pages were fetched with web tools that convert or summarise a
page, so quotes are as returned by those tools; the Groq table was also read in a
browser. Anything a page does not say is marked **not verified**. The database numbers in
section 3 come from the SELECT queries printed there; re-run them with the commands given.

## 0. Read this first: two blockers for the spec as written

1. **A free Hugging Face account cannot create a Docker Space any more.** The Spaces
   overview says: "Gradio and Docker Spaces run on compute and require a paid plan to
   create: PRO for personal accounts, Team or Enterprise for organizations." The hardware
   page repeats it: "CPU Basic has no hourly cost, but creating a new Space that runs on
   compute (Gradio or Docker) requires a paid plan." PRO costs "$9 /month". That breaks
   the project rule "everything free, no credit card".
2. **A Space may not be able to reach Neon at all.** The Spaces overview says: "you can
   make requests through the standard HTTP and HTTPS ports (80 and 443) along with port
   8080. Any requests going to other ports will be blocked." Neon says: "Neon uses the
   default Postgres port, `5432`." So, per the current docs, the API in a Space could not
   open its database connection. Not tested (testing needs a Space). Older forum posts
   (2023) say HF staff opened 5432; a user wrote in April 2025 that "the 5432 port is still
   closed". The current docs win.

So the spec cannot be met as written. Decision **D1** in section 5 lists the options.
The rest of this plan is written so that the Neon, Vercel and MCP parts work with any
backend host, and the Space part works if the owner accepts PRO and the port problem is
solved.

## 1. What runs where

| piece | runs on | talks to |
|---|---|---|
| UI (Next.js, `ui/`) | Vercel Hobby | the API, only from its server-side routes (`ui/lib/server/forward.ts`), at the server-only `MAPPER_API_URL` |
| API (FastAPI, `compliance_mapper/api.py`) | a container (spec: HF Space, Docker, CPU Basic) | Neon (Postgres protocol, port 5432), Groq (HTTPS), Hugging Face Hub (model download, HTTPS) |
| database | Neon Free, Postgres 17 + `vector` | — |
| LLM verifier | Groq `openai/gpt-oss-120b` only (the Gemini fallback needs `LIVE_GEMINI_FALLBACK=on` in `.env`; off by default, D4) | — |
| MCP thin client (`compliance_mapper/mcp_remote.py`) | the user's machine | the API, over HTTPS, with the bearer token from `COMPLIANCE_MAPPER_API_TOKEN` (the API requires it, D2) |

What the API needs at start (`compliance_mapper/live_wiring.py`): Postgres with
`001_core.sql`, `002_mappings.sql` and (since 2026-12-09) `003_mapping_provenance.sql`
applied and the `live:all-standards` rows present
(it stops otherwise), a `GROQ_API_KEY` in the repo's `.env` (it stops otherwise), and no
blocked shell variable set (`llm_client.BLOCKED_ENV_VARS`, e.g. `LANGSMITH_TRACING`).
`DATABASE_URL` is read from the process environment (`config.database_url()`), not from
`.env`. The embedding model `BAAI/bge-m3` is loaded on the first `POST /map`, not at
start. LangGraph's checkpoint tables are created at start (`PostgresSaver.setup()`).

## 2. Free tiers, as read on 2026-12-03

### Hugging Face Spaces (Docker SDK, CPU Basic)

| question | answer | source |
|---|---|---|
| hardware | CPU Basic: "2 vCPU", "16 GB", disk "50 GB", price "Free!" | [spaces-gpus](https://huggingface.co/docs/hub/spaces-gpus) |
| can a free account create a Docker Space? | **No.** "Gradio and Docker Spaces run on compute and require a paid plan to create: PRO for personal accounts". Free personal accounts "can still host up to 2 Gradio Spaces running on ZeroGPU". | [spaces-overview](https://huggingface.co/docs/hub/spaces-overview) |
| PRO price | "$9 /month"; PRO lists "Host ZeroGPU, Gradio & Docker Spaces" | [pricing](https://huggingface.co/pricing) |
| card needed | PRO is paid, so a payment method is needed. The page names a card only for Team ("Get Team (via credit card)"); which methods PRO accepts: **not verified** | [pricing](https://huggingface.co/pricing) |
| disk | "50GB of (not persistent) disk space"; "The data written on disk is lost whenever your Docker Space restarts." | [spaces-overview](https://huggingface.co/docs/hub/spaces-overview), [spaces-sdks-docker](https://huggingface.co/docs/hub/spaces-sdks-docker) |
| persistent storage | "The persistent storage feature is no longer available"; Storage Buckets can be attached instead (their price and free amount: **not verified**) | [spaces-config-reference](https://huggingface.co/docs/hub/spaces-config-reference), [spaces-storage](https://huggingface.co/docs/hub/spaces-storage) |
| sleep | "If your Space runs on the default `cpu-basic` hardware, it will go to sleep if inactive for more than a set time (currently, 48 hours). Anyone visiting your Space will restart it automatically." A custom sleep time needs paid hardware. | [spaces-gpus](https://huggingface.co/docs/hub/spaces-gpus) |
| cold start time | no number on the pages read: **not verified**. Whether an API request (not a browser visit) wakes a sleeping Space: **not verified** | — |
| build time limit | no number on the pages read: **not verified**. Start-up limit: `startup_duration_timeout` "Defaults to 30 minutes" | [spaces-config-reference](https://huggingface.co/docs/hub/spaces-config-reference) |
| port | `app_port`: "Default port is `7860`" | [spaces-config-reference](https://huggingface.co/docs/hub/spaces-config-reference) |
| outbound network | only ports 80, 443 and 8080; "Any requests going to other ports will be blocked." | [spaces-overview](https://huggingface.co/docs/hub/spaces-overview) |
| secrets and variables | Secrets "are private and their value cannot be read from the Space's settings page once set"; at runtime "you can access the secrets as environment variables"; at build time only through `RUN --mount=type=secret`. Variables "are publicly accessible and viewable". A variable or secret with a reserved name (e.g. `SPACE_ID`, `OMP_NUM_THREADS`) "stops the Space from starting". | [spaces-sdks-docker](https://huggingface.co/docs/hub/spaces-sdks-docker), [spaces-overview](https://huggingface.co/docs/hub/spaces-overview) |
| container user | "The container runs with user ID 1000." | [spaces-sdks-docker](https://huggingface.co/docs/hub/spaces-sdks-docker) |
| visibility | public, protected (PRO and up), private. Private: "the source code and the running app are only accessible to the owner and collaborators" and "other users will receive a `404` error". | [spaces-overview](https://huggingface.co/docs/hub/spaces-overview) |
| calling a private Space | "The `Authorization` header is required for private Spaces", with a token with "**READ** permissions". The docs show it for a Gradio Space's API; for a Docker (FastAPI) Space: **not verified**. Fine-grained tokens can give "access to specific resources". | [spaces-api-endpoints](https://huggingface.co/docs/hub/spaces-api-endpoints), [security-tokens](https://huggingface.co/docs/hub/security-tokens) |
| model at build time | `preload_from_hub` downloads Hub files "during the build time" into `~/.cache/huggingface/hub` | [spaces-config-reference](https://huggingface.co/docs/hub/spaces-config-reference) |
| ZeroGPU (the free option) | "exclusively compatible with the **Gradio SDK**"; free accounts "(verified email, account older than 30 days) can host up to 2"; free daily GPU quota "5 minutes" | [spaces-zerogpu](https://huggingface.co/docs/hub/spaces-zerogpu) |

### Neon (Free plan)

| question | answer | source |
|---|---|---|
| price, card | "$0/month"; "The Free plan is permanent (not a trial); no credit card required." | [pricing](https://neon.com/pricing) |
| projects | 100 | [pricing](https://neon.com/pricing) |
| storage | "1 GB/project, 20 GB account total"; over the limit, inserts, updates and deletes fail | [plans](https://neon.com/docs/introduction/plans) |
| compute | "100 CU-hours/project/month (enough to run a 0.25 CU compute in a project for 400 hours/month)"; autoscaling "Up to 2 CU (8 GB RAM)"; when used up, "your compute is suspended until the next billing period or until you upgrade" | [plans](https://neon.com/docs/introduction/plans) |
| network egress | "5 GB per project included" | [pricing](https://neon.com/pricing) |
| scale to zero | "Free: 5 min inactivity; cannot disable". "If there are no active queries for 5 minutes ... your compute is automatically placed into an idle state." "Only the truly inactive connections are closed". | [plans](https://neon.com/docs/introduction/plans), [compute-lifecycle](https://neon.com/docs/introduction/compute-lifecycle) |
| wake-up time | "Activation generally takes a few hundred milliseconds. However, if your Neon project has been idle for more than 7 days, you may experience a slightly longer activation time." | [compute-lifecycle](https://neon.com/docs/introduction/compute-lifecycle) |
| pgvector | `vector` **0.8.7** on PG17 (same as the local database, see section 3); "Install with CREATE EXTENSION vector;" | [pg-extensions](https://neon.com/docs/extensions/pg-extensions) |
| Postgres 17 | the extension table has columns PG14 to PG19, with pgvector 0.8.7 for PG17; picking 17 when creating the project: **not verified** until the project is created | [pg-extensions](https://neon.com/docs/extensions/pg-extensions) |
| connections | 0.25 CU: `max_connections` 112, "Seven connections are reserved", so 105 for the app | [connection-pooling](https://neon.com/docs/connect/connection-pooling) |
| pooler | PgBouncer "in transaction mode"; not supported on pooled connections: `SET`, `LISTEN`/`NOTIFY`, SQL `PREPARE`, session advisory locks; "Always use a direct connection for pg_dump." | [connection-pooling](https://neon.com/docs/connect/connection-pooling) |
| port | "Neon uses the default Postgres port, `5432`." | [connect-from-any-app](https://neon.com/docs/connect/connect-from-any-app) |
| history | "6 hours (1 GB limit)". Whether a restore can be done on Free: the two pages disagree in the fetched text, **not verified** | [pricing](https://neon.com/pricing), [plans](https://neon.com/docs/introduction/plans) |

### Vercel (Hobby)

| question | answer | source |
|---|---|---|
| price | "$0/mo"; "The Hobby plan is free." | [pricing](https://vercel.com/pricing), [plans](https://vercel.com/docs/plans) |
| card needed | none of the pages read says; upgrading to Pro asks to "Enter your card details". For Hobby sign-up: **not verified** | [plans/hobby](https://vercel.com/docs/plans/hobby) |
| non-commercial | Terms, section 4: "You shall only use the Services under a Hobby plan for your personal or non-commercial use." The terms do not define "commercial". Terms page last updated 2026-10-19. | [terms](https://vercel.com/legal/terms) |
| function duration | Hobby: default 300 s, maximum 300 s, with fluid compute "(enabled by default)" | [duration](https://vercel.com/docs/functions/configuring-functions/duration) |
| function usage | 1,000,000 invocations; Active CPU 4 CPU-hrs; provisioned memory 360 GB-hrs | [plans/hobby](https://vercel.com/docs/plans/hobby) |
| bandwidth | Fast Data Transfer first 100 GB; Fast Origin Transfer first 10 GB | [plans/hobby](https://vercel.com/docs/plans/hobby) |
| builds | 2 build vCPUs, 8 GB, 64 GB disk; 100 deployments per day; a build-minute cap: not on the pages read, **not verified** | [plans/hobby](https://vercel.com/docs/plans/hobby) |
| over the limit | "Hobby plans will be paused when they exceed the included free tier usage"; "you will have to wait until 30 days have passed" | [plans](https://vercel.com/docs/plans), [plans/hobby](https://vercel.com/docs/plans/hobby) |
| environment variables | "encrypted at rest"; "Secret values are write-only after saving"; changes "only apply to new deployments"; `NEXT_PUBLIC_` variables are inlined "into the client bundle at build time"; 64 KB in all | [environment-variables](https://vercel.com/docs/environment-variables) |
| private UI | Hobby has "Vercel Authentication for preview and production deployments" (Deployment Protection) | [plans/hobby](https://vercel.com/docs/plans/hobby) |
| logs | runtime logs: "1 hour of logs" | [plans/hobby](https://vercel.com/docs/plans/hobby) |

### Groq (free plan), model `openai/gpt-oss-120b`

| question | answer | source |
|---|---|---|
| limits | "Free Plan Limits" tab: **30** requests/min, **1K** requests/day, **8K** tokens/min, **200K** tokens/day (the "Developer Plan Limits" tab shows 1K / 500K / 250K for RPM / RPD / TPM, so the tabs differ) | [rate-limits](https://console.groq.com/docs/rate-limits) |
| scope | "Rate limits apply at the organization level, not individual users." A second key in the same organization shares the same limits. | [rate-limits](https://console.groq.com/docs/rate-limits) |
| exact limits | "You can view the current, exact rate limits for your organization on the limits page" (needs a login): **not checked** | [rate-limits](https://console.groq.com/docs/rate-limits) |
| over the limit | "`429 Too Many Requests`"; `retry-after` "In seconds" | [rate-limits](https://console.groq.com/docs/rate-limits) |
| data | "By default, Groq does not retain customer data for inference requests"; inputs and outputs may be logged temporarily, "retained for up to 30 days". Whether they are used for training: not stated, **not verified** | [your-data](https://console.groq.com/docs/your-data) |
| card needed for the free plan | not read on this pass: **not verified** | — |

What this means for a public demo. The step-4 run made 254 answered calls with
260,703 input and 195,445 output tokens (151,358 of the output were reasoning), from
`tokens` in `results/w2_dev_s4_verify-openai-gpt-oss-120b_threshold.json` (written by
`scripts.verify_candidates`). That is **1,796 tokens per mapping** on average
(1,026 in + 769 out). These averages and the table below are printed by
`uv run python -m scripts.token_budget results/w2_dev_s4_verify-openai-gpt-oss-120b_threshold.json --tokens-per-day 200000 --tokens-per-minute 8000`
(the two limits from Groq's page above). Live prompts use the live index, whose topic texts are a little
longer than the held-out ones (section 3), so a live mapping may cost a little more: not
measured.

| limit | mappings it allows |
|---|---|
| 200K tokens/day | **111 mappings per day**, for the whole organization (scored runs included) |
| 8K tokens/min | 4 per minute; a 5th in the same minute will likely get a 429 |
| 1K requests/day, 30/min | not the binding limits |

When Groq answers 429, the live service does not fail: with the fallback off (D4), the
proposal keeps the retriever's order and `verifier_error` names the 429
(`compliance_mapper/live.py`, `make_verify`). The mapping is still queued for review.

### Other data and terms

| question | answer | source |
|---|---|---|
| OpenCRE licence | the OWASP/OpenCRE repository is "CC0-1.0"; its LICENSE file is "CC0 1.0 Universal", a public-domain dedication | [github.com/OWASP/OpenCRE](https://github.com/OWASP/OpenCRE), [LICENSE](https://raw.githubusercontent.com/OWASP/OpenCRE/main/LICENSE) |
| OpenCRE data terms | the repository README states no separate terms for the data or mappings; a separate terms page on opencre.org: **not found / not verified**. Whether CC0 also covers the third-party standards' text that OpenCRE quotes: not stated, **not verified** | same |
| Gemini free tier (optional fallback) | "When you use Unpaid Services ... Google uses the content you submit to the Services and any generated responses to provide, improve, and develop Google products"; "human reviewers may read, annotate, and process your API input and output"; "Do not submit sensitive, confidential, or personal information to the Unpaid Services." (effective March 23, 2026). Gemini's current rate limits: not re-read, **not verified** | [aistudio.google.com/docs/terms](https://aistudio.google.com/docs/terms) |
| Cloudflare Quick Tunnels (option D1-b) | "You do not need a Cloudflare account or domain."; "Quick Tunnels are for testing and development."; "up to 200 in-flight requests"; "no uptime guarantee"; no Server-Sent Events. Cost: not stated, **not verified** | [trycloudflare](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/do-more-with-tunnels/trycloudflare/) |

## 3. Database size (measured read-only on the local database, 2026-12-03)

Every number in this section is printed by `scripts/db_sizes.py`, which runs SELECT
queries only, in a read-only session, against the compose database (`localhost:5433`,
db `compliance_mapper`). To re-run it:

```bash
uv run python -m scripts.db_sizes
```

Results:

- Server: PostgreSQL 17.12; extension `vector` 0.8.7 (Neon lists 0.8.7 for PG17).
- Whole database: **41,080,499 bytes**.

| table | total | heap | indexes | rows |
|---|---:|---:|---:|---:|
| `topic_embeddings` | 25,664 kB | 1,496 kB | 9,992 kB (HNSW 9,272 kB) | 2,610 = 5 variants × 522 |
| `standard_sections` | 3,880 kB | 2,008 kB | 1,744 kB | 3,141 |
| `section_topic_links` | 2,072 kB | 1,072 kB | 960 kB | 7,101 (2,026 `Linked To`, 5,075 `Automatically linked to`) |
| `topics` | 200 kB | 120 kB | 40 kB | 522 |
| the six others (`checkpoint_blobs`, `checkpoint_writes`, `checkpoints`, `mappings`, `schema_migrations`, `checkpoint_migrations`) | 24 to 48 kB each | | | 0, except `schema_migrations` 2 and `checkpoint_migrations` 10 |

`topic_embeddings` per variant (each 522 rows, vectors 2,090 kB each):

| variant | text | tsvector | needed live? |
|---|---:|---:|---|
| `live:all-standards` | 123 kB | 153 kB | **yes**, the only one the API reads |
| `exclude:ASVS` | 76 kB | 109 kB | no |
| `exclude:CWE` | 113 kB | 142 kB | no |
| `exclude:ISO 27001` | 120 kB | 151 kB | no |
| `exclude:NIST 800-53 v5` | 114 kB | 141 kB | no |

**Leave the four `exclude:*` variants out.** The live service never reads them; they
are eval data. Leaving them out also means an eval pointed at Neon by mistake fails
loudly (search refuses a missing `exclude:<X>` variant, CLAUDE.md leakage rules) instead
of running against a copy.

**Fits the free storage easily.** Even the whole local database (41,080,499 bytes) is far
under Neon's 1 GB per project. The live subset is smaller still, since it leaves out four
of the five variants in `topic_embeddings`; its real size is printed by the check in step
4.3 (not estimated here). Growth per mapping (one `mappings` row plus LangGraph checkpoints)
is not measured: both tables are empty locally.

## 4. Step-by-step plan (run only after "go")

Placeholders: `<neon-direct-url>` is Neon's **direct** (not `-pooler`) connection string,
`<api-host>` is the backend's public HTTPS address. Never paste either into a file in this
repo, a commit, an issue or a chat.

### 4.1 Neon project

1. Sign up for Neon Free. Create one project, Postgres **17**, in the region closest to
   the backend host. Set autoscaling to the smallest size the console offers (0.25 CU
   gives 400 hours a month within the 100 CU-hours).
2. Copy the **direct** connection string. The migration and the load use it because
   Neon's pooling page says to use a direct connection for schema migrations and
   `pg_dump`. The API uses it too: it holds at most 8 connections (two pools of
   `POOL_MAX_SIZE = 4`), far below 105, so it does not need the pooler.
3. Check (on the laptop, SELECT only):

   ```bash
   read -rs NEON_URL   # paste the direct string, press Enter; it stays out of shell history
   docker compose exec -T db psql "$NEON_URL" -c "SHOW server_version"
   ```

   Expect 17.x. (The compose container has `psql` 17; the laptop has none. The URL is
   visible in the laptop's process list while the command runs.)

### 4.2 Schema: migrate on Neon

```bash
DATABASE_URL="$NEON_URL" uv run python -m scripts.migrate
```

This applies `001_core.sql` (it runs `CREATE EXTENSION IF NOT EXISTS vector`, which Neon
supports), `002_mappings.sql` and `003_mapping_provenance.sql`, and records each in
`schema_migrations`, which
`live_wiring.check_database` requires. Check:

```bash
docker compose exec -T db psql "$NEON_URL" -c "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
docker compose exec -T db psql "$NEON_URL" -c "SELECT filename FROM schema_migrations ORDER BY 1"
```

Expect `0.8.7` and the three file names.

### 4.3 Data: copy rows, do not re-embed

**Choice: copy the rows from the local database.** Do not run `load_data` and
`embed_topics --live` against Neon. Why:

- embedding is the heavy step on the 8 GB laptop: the live index took 89 s to load the
  model and 177 s to embed 522 texts, with 2,153 MB on MPS
  (`results/embed_live-all-standards.json`); copying needs no model at all;
- the copied vectors are exactly the ones the local live service uses, so the deployed
  index is the same index, not a fresh one that could differ slightly;
- only the needed rows move: the four `exclude:*` variants stay local.

Copy parents first (topics, then sections, then links, then embeddings). The generated
`text_search` columns are left out; Neon computes them. Each command reads from the local
database and writes to Neon:

```bash
docker compose exec -T db psql -U mapper -d compliance_mapper -v ON_ERROR_STOP=1 \
  -c "\copy (SELECT cre_id, name, description, parent_cre_ids FROM topics) TO STDOUT" \
| docker compose exec -T db psql "$NEON_URL" -v ON_ERROR_STOP=1 \
  -c "\copy topics (cre_id, name, description, parent_cre_ids) FROM STDIN"

docker compose exec -T db psql -U mapper -d compliance_mapper -v ON_ERROR_STOP=1 \
  -c "\copy (SELECT standard_name, section_id, section_text, hyperlink FROM standard_sections) TO STDOUT" \
| docker compose exec -T db psql "$NEON_URL" -v ON_ERROR_STOP=1 \
  -c "\copy standard_sections (standard_name, section_id, section_text, hyperlink) FROM STDIN"

docker compose exec -T db psql -U mapper -d compliance_mapper -v ON_ERROR_STOP=1 \
  -c "\copy (SELECT standard_name, section_id, cre_id, link_type FROM section_topic_links) TO STDOUT" \
| docker compose exec -T db psql "$NEON_URL" -v ON_ERROR_STOP=1 \
  -c "\copy section_topic_links (standard_name, section_id, cre_id, link_type) FROM STDIN"

docker compose exec -T db psql -U mapper -d compliance_mapper -v ON_ERROR_STOP=1 \
  -c "\copy (SELECT cre_id, variant, model, topic_text, embedding FROM topic_embeddings WHERE variant = 'live:all-standards' AND model = 'BAAI/bge-m3') TO STDOUT" \
| docker compose exec -T db psql "$NEON_URL" -v ON_ERROR_STOP=1 \
  -c "\copy topic_embeddings (cre_id, variant, model, topic_text, embedding) FROM STDIN"

docker compose exec -T db psql "$NEON_URL" -c "ANALYZE"
```

The `Automatically linked to` links are copied too (simple and FK-safe, 2 MB); the API
never serves them (`LINKED_SECTIONS_SQL` reads `Linked To` only).

Check (must match section 3):

```bash
docker compose exec -T db psql "$NEON_URL" -c "SELECT (SELECT count(*) FROM topics) AS topics, (SELECT count(*) FROM standard_sections) AS sections, (SELECT count(*) FROM section_topic_links) AS links, (SELECT count(*) FROM topic_embeddings) AS embeddings"
docker compose exec -T db psql "$NEON_URL" -c "SELECT variant, model, count(*) FROM topic_embeddings GROUP BY 1, 2"
docker compose exec -T db psql "$NEON_URL" -c "SELECT pg_size_pretty(pg_database_size(current_database()))"
```

Expect 522, 3,141, 7,101, 522; one row `live:all-standards | BAAI/bge-m3 | 522`; and a
size well under 1 GB.

### 4.4 Backend container (spec: HF Docker Space; see D1 first)

The image comes from the repo's `Dockerfile` and `docker/entrypoint.sh` (written in
parallel; read here on 2026-12-03, not built). What they already do, checked against
what a Space needs:

| need | in the current Dockerfile / entrypoint |
|---|---|
| listen on all interfaces, port 7860 | yes: `CMD` runs `python -m compliance_mapper.api --host 0.0.0.0 --port "$PORT"`, `PORT=7860` |
| run as user ID 1000 | yes: user `app`, uid 1000 |
| the `embed`, `llm` and `api` extras from `uv.lock` | yes, with CPU-only torch on Linux (`2.15.0+cpu` in `uv.lock`, no CUDA packages; docs/DOCKER.md); image size not measured |
| keys from platform secrets into `/app/.env` | **no** (D3): the entrypoint copies nothing from the environment; earlier draft: if `/app/.env` is empty, the entrypoint copies the allowed names that are set (`GROQ_API_KEY`, `GEMINI_API_KEY`, `LIVE_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT`) into it and removes them from the environment; nothing else is copied (that draft was removed: D3 is "no") |
| `MAPPER_API_TOKEN` (D2) | read from the mounted `.env` only; the entrypoint removes it from the environment |
| the model in the image | **no**: "No model weights are downloaded here: BAAI/bge-m3 downloads at run time, on the first POST /map, into HF_HOME". On a Space the disk is wiped on every restart, so every wake-up downloads about 2.2 GB again on its first mapping |

For a Space, add the model at build time: either a download step in the Dockerfile, or
`preload_from_hub` in the Space's README YAML. Hugging Face warns that preloading saves
to `~/.cache/huggingface/hub` and "If ... you changed your `HF_HOME` variable, this
preloading does not follow that"; the Dockerfile sets `HF_HOME`, so whether a preload
would be found: **not verified**. Pin a revision either way. The local Hugging Face
cache's `refs/main` for `BAAI/bge-m3` is `5617a9f61b028005a4858fdac845db406aefb181`
(read on 2026-12-03), and the cache also holds `model.safetensors` from the Hub's
`refs/pr/130`. Which revision built the local live index is not recorded in the embed
reports: **not verified**.

A Space is configured by the YAML block in the repo's root `README.md` (`sdk: docker`,
`app_port: 7860`). Do not add that block to this project's README; push a small separate
Space repo (README with the YAML, the Dockerfile, the source at a pinned commit).

Secrets on the Space (Settings, "Secrets", never "Variables": variables are public):

| name | value | note |
|---|---|---|
| `DATABASE_URL` | `<neon-direct-url>` | read from the environment by `config.database_url()` |
| `GROQ_API_KEY` | a Groq key made for this deployment | same organization = same limits, but it can be revoked alone |
| `MAPPER_API_TOKEN` | a long random string | required (D2 is done; `docs/API.md`) |
| `GEMINI_API_KEY` | leave unset | see D4 |
| `LIVE_GEMINI_FALLBACK` | leave unset (off) | see D4 |

Never set any name in `llm_client.BLOCKED_ENV_VARS` (e.g. `LANGSMITH_TRACING`,
`LANGCHAIN_TRACING_V2`, `GROQ_BASE_URL`): the API refuses to start with one. Also do not
put `LIVE_TRACING=on` with a `LANGSMITH_API_KEY` in the mounted `.env` for a live
session: together they switch tracing on (D5). The entrypoint ignores both names when they
come from the environment (D3).

Checks, in order:

1. Space logs show `[live] Gemini fallback: off (...)`,
   `[live] LLM providers active: groq; models in order: ['groq/openai/gpt-oss-120b'];
   tracing: False` and `auto-accept threshold: None`. With the port problem, start-up fails here with a
   connection timeout to Neon instead.
2. `curl -s https://<api-host>/health` gives `{"status":"ok"}`.
3. `curl -s -H "Authorization: Bearer $TOKEN" https://<api-host>/topics/616-305` gives the topic (database read, no model); without the header it is a 401.
4. One mapping (costs about 1,800 Groq tokens; the first one also loads the model):

   ```bash
   curl -s -X POST https://<api-host>/map -H 'content-type: application/json' \
     -H "Authorization: Bearer $MAPPER_API_TOKEN" -d '{"query": "All admin logins need an OTP"}'
   ```

   Expect `"status": "pending_review"`, `"verifier": "groq/openai/gpt-oss-120b"`,
   `"verifier_error": null`. Then `GET /review` lists it.

### 4.5 UI on Vercel

1. Import the repo into Vercel Hobby, root directory `ui/`.
2. Environment variables (type **Secret**, Production): `MAPPER_API_URL` =
   `https://<api-host>`; `MAPPER_API_TOKEN` if D2 is accepted. Never give them a
   `NEXT_PUBLIC_` prefix (that puts the value into the browser code). Changes need a
   redeploy.
3. Turn on Deployment Protection ("Vercel Authentication", on Hobby) until the owner
   decides the UI may be public (D2).
4. Function time: Hobby allows 300 s and that is also the default, so the `/api/map`
   route needs no setting. A cold first mapping can still exceed it (D6).
5. Check: open the UI, map one rule, see it in the review list, open one topic.

### 4.6 MCP thin client

`compliance_mapper/mcp_remote.py` (setup guide `docs/MCP-REMOTE.md`, written in parallel)
needs only the API's URL, and the token if D2 is accepted:

```bash
COMPLIANCE_MAPPER_API_TOKEN=... uv run --extra api python -m compliance_mapper.mcp_remote --api-url https://<api-host>
```

It allows plain `http` only for local hosts, sends the token only to that host (no
redirects followed), and waits up to 180 s for `POST /map` (`--map-timeout` raises it,
which a cold start may need, D6). Check: in an MCP client, call
`get_topic` with `616-305`, then `map_control` once.

### 4.7 Roll back and tear down

| piece | roll back | tear down |
|---|---|---|
| UI | redeploy the previous commit; or switch Deployment Protection back on | delete the Vercel project |
| backend | revert the Space repo commit (each push rebuilds); or pause the Space (Settings) | delete the Space |
| database | the local database stays the source of truth: drop and re-create the Neon project, repeat 4.2 and 4.3 | first export the decisions (below), then delete the Neon project |
| keys | rotate `MAPPER_API_TOKEN` in the Space, Vercel (redeploy) and MCP clients | revoke the deployment's Groq key; delete any HF token made for it |

Export the review decisions before any teardown (they exist only on Neon):

```bash
docker compose exec -T db psql "$NEON_URL" -c "\copy (SELECT * FROM mappings ORDER BY created_at) TO STDOUT WITH CSV HEADER" > mappings-export.csv
```

Keep that file outside the repo or under a gitignored path; it holds rule texts and
reviewer names.

## 5. Risks and decisions for the owner

**D1. Backend host (blocking).** (Decided 2026-12-03: d + b; see the box at the top.) The spec's host is not free (PRO, $9/month) and,
per the docs, cannot reach Neon's port 5432. Options:

| option | free, no card? | works with Neon? | cost to the project |
|---|---|---|---|
| a. HF PRO + Docker Space | no | not per the docs; would need Postgres inside the container (decisions lost on restart unless a Storage Bucket is attached) | breaks the "free" rule; bigger change |
| b. backend on the laptop + Cloudflare Quick Tunnel, UI on Vercel | yes (tunnel cost not stated) | Neon not needed: keep the local Docker Postgres | up only while the laptop is on and awake ("for testing and development", "no uptime guarantee"); the 8 GB limit applies |
| c. another free host with about 4 GB RAM, outbound 5432 and no card | none found or checked in this pass | — | a new check before go |
| d. no public backend: record the demo video locally; publish the UI, image and this plan | yes | — | no live link |

Not tried: a Gradio ZeroGPU Space (free, Gradio only, would need a rewrite of the
service around Gradio). Suggestion: **d** for the week-4 demo, **b** for a short live
session if a link is needed. The owner decides.

**D2. The API has no login.** (Decided 2026-12-03: yes, a token; see the box at the top.) Anyone who finds the URL can `POST /map` (spends the
organization's Groq quota: about 111 mappings a day in all) and `POST /review/{id}`
(writes decisions into the record of truth). `docs/API.md` says the API is safe today
only because it listens on `127.0.0.1`. Smallest free fix: **one shared bearer token**,
checked by the API on every endpoint except `GET /health`; the UI's server routes and
the MCP thin client send it (the thin client already supports
`COMPLIANCE_MAPPER_API_TOKEN`). It works on any host. Plus: keep the Vercel UI behind
Vercel Authentication until the owner opens it, because a public UI that holds the token
lets anyone map and review through it. A private Space + HF token would also work but
needs PRO, and token access to a private Docker Space is not verified. Code: section 6.

**D3. Platform secrets vs "keys only from the repo's `.env`".** (Decided 2026-12-03: no; the opt-in bridge described below was removed.) The code reads provider
keys only from `<repo>/.env` (`compliance_mapper/env_file.py`), so a key exported in the
owner's shell for another project is never used. Platforms hand secrets to the container
only as environment variables. `docker/entrypoint.sh` has the bridge, off by default:
only with `COMPLIANCE_MAPPER_KEYS_FROM_ENV=yes`, when `/app/.env` is empty, it copies a
fixed allow-list of names from the environment into it and removes them from the
environment (without the opt-in it ignores them); its header says "OWNER DECISION PENDING".
Proposal: a dated amendment that allows this in the container only, with the allow-list
for production cut to `GROQ_API_KEY` and `MAPPER_API_TOKEN` (and `GEMINI_API_KEY` only
if D4 changes). The reason for the rule (foreign keys exported in the owner's shell) does
not exist in a container, but the rule's words do, so the owner must accept it. Never use
a build-time secret to write `.env`: it would end up in an image layer.

**D4. Gemini fallback in production: off.** (Done 2026-12-03, owner: live sessions use
Groq only. The fallback is off unless `.env` says `LIVE_GEMINI_FALLBACK=on`, meant
for the owner's local testing; a `GEMINI_API_KEY` alone does not switch it on, and
the start-up log names the active providers.) Google's terms for the unpaid tier say
prompts are used to improve its products, may be read by human reviewers, and "Do not
submit sensitive, confidential, or personal information". Users may paste company policy
text. With the fallback off, a Groq 429 returns the retriever order with
`verifier_error`.

**D5. LangSmith tracing: off in production.** It is off unless `.env` has
`LIVE_TRACING=on` and a key (`docs/TRACING.md`); when on, every rule text, prompt, answer,
reviewer name and note is sent to LangSmith. Since D3 is "no", these settings can only
come from the mounted `.env`: keep `LIVE_TRACING` off there for live sessions.

**D6. Sleep and cold starts.** What a user may see after a quiet period:

| layer | what happens | time |
|---|---|---|
| Space (asleep after 48 h idle) | restarts on a visit | not verified |
| model | loaded on the first `POST /map` after each start; with today's Dockerfile also downloaded (about 2.2 GB) after each start | 89 s to load on the M1 (MPS) from local cache (`results/embed_live-all-standards.json`); on 2 vCPU and for the download: not measured |
| Neon (idle after 5 min) | wakes on the next query | "a few hundred milliseconds" |
| Neon closed connections | the API's pools keep idle connections; Neon closes them when it suspends; psycopg_pool 3.3.3 hands out a connection without testing it unless `check` is set (`check=None` default, read from the installed package) | the first request after 5 idle minutes may get a 500: fix in section 6 |
| limits on waiting | Vercel function 300 s; MCP thin client 180 s | — |

So the first mapping after a long pause can take minutes or time out, and a retry then
works. The UI should say "the service is waking up, try again in a minute" on a 502/504
(UI change, section 6).

**D7. Groq quota is shared with scored runs.** Limits are per organization, so demo
traffic and the final TEST run (CLAUDE.md, scored once at the end) draw on the same
200K tokens a day, and a scored run stops on a per-day 429
(`docs/ABLATION.md`, step 4). Pause the deployment (or keep it private) while a scored
run is going. A separate Groq organization would separate the quota; whether Groq's
terms allow that: not verified.

**D8. Data made public.** `GET /topics/{cre_id}` serves topic names and the
expert-linked sections, with each section's hyperlink. The database holds 24
standards; PCI DSS, CAPEC and DSOMM have no expert links and Secure Headers has no
links (`docs/opencre-data.md`), so no topic lists their sections. Owner decision
(2026-12-03): the API returns full section text only for an allow-list of standards
whose licences were checked (`NOTICE.md`); ISO 27001, Cloud Controls Matrix and ETSI
show their section id and title; any other standard, PCI DSS included, only its id
(`docs/API.md`, "Section text shown by `GET /topics`"). In 21 of the 24 standards the section texts are short titles
(average under 60 characters), but **PCI DSS** (350 sections, average 490 characters),
**ASVS** (277, average 172) and **NIST SSDF** (44, average 156) carry fuller requirement
text (printed by `uv run python -m scripts.db_sizes`, section 3). OpenCRE's repository is
CC0 1.0. The standards whose text is committed to this repo were checked on 2026-12-03
(`NOTICE.md`); PCI DSS, CAPEC and Secure Headers were not checked, and the service
shows none of their text. Proposal: an attribution
line in the UI and README ("Topic data: OWASP OpenCRE, CC0 1.0; section texts belong to
their standards' owners; links go to the sources"). The NIST OSCAL statements are not in
the database (query text only), so they are not served. The source code is visible to
everyone if the Space is public.

**D9. Vercel "personal or non-commercial use".** A portfolio demo that earns nothing
reads as personal use, but Vercel does not define "commercial". The owner judges.

**D10. Facts change.** Hugging Face changed who can create Docker Spaces. Re-read the
four providers' pages on go day.

## 6. Code changes this plan needs (not made here; each file belongs to another owner)

| file | change | why |
|---|---|---|
| `compliance_mapper/api.py` (+ `tests/test_api.py`, `docs/API.md`) | **done (D2):** `Authorization: Bearer <MAPPER_API_TOKEN>` on every endpoint except `GET /health`, compared with `hmac.compare_digest`; token read from `.env`; the API refuses to start without a usable token on any `--host` (a tunnel connects from localhost) | D2 |
| `.env.example` | **done:** `MAPPER_API_TOKEN=` | D2 |
| `compliance_mapper/live_wiring.py` (`open_pool`) | pass `check=ConnectionPool.check_connection` (exists in the pinned psycopg_pool 3.3.3) | D6: Neon closes idle connections |
| `ui/lib/server/forward.ts` | **done:** sends `Authorization: Bearer` from a server-only `MAPPER_API_TOKEN`. Not done: a fetch timeout under 300 s; a clear "waking up" message on 502/504 | D2, D6 |
| `Dockerfile` | for a Space: the model in the image at a pinned revision (today it downloads on the first `POST /map` after every start) | 4.4, D6 |
| `docker/entrypoint.sh` | **done (D3 "no"):** copies nothing from the environment; removes `MAPPER_API_TOKEN`, the LLM keys and the LangSmith names from it | D2, D3, D5 |
| `CLAUDE.md` | not needed: D3 is "no" and D1 is not PRO | D1, D3 |
| `README.md`, UI | attribution line; "do not paste confidential text" note | D4, D8 |

`compliance_mapper/mcp_remote.py` needs no change: it already sends an optional bearer
token. It reads that token from an environment variable; whether that fits the `.env`
rule is part of D3.

## 7. Go checklist

- [ ] D1 decided: which backend host. If HF: PRO accepted in writing and the port-5432
      problem solved.
- [ ] D2 decided; if a token: the API change merged and tested; token generated; the UI
      sends it; Vercel Authentication on.
- [x] D3 decided "no" (2026-12-03): keys only through the mounted `.env`.
- [x] D4 done (2026-12-03): the Gemini fallback is off unless `LIVE_GEMINI_FALLBACK=on`;
      leave it unset in production.
- [ ] D5: no tracing names set.
- [ ] The pool `check` change merged (D6); the UI shows a waking-up message.
- [ ] The image builds and answers `/health` on port 7860 locally (lead's check, not run
      here).
- [ ] A Groq key made for the deployment; no scored run planned while it is up (D7).
- [ ] Attribution line in the UI and README (D8); D9 accepted.
- [ ] The four providers' pages re-read on go day (D10).
- [ ] Teardown understood; the `mappings` export command ready.

## 8. Everything marked "not verified"

- HF: which payment methods PRO accepts; cold start time; whether an API request wakes a
  sleeping Space; any build time limit; Storage Bucket price and free amount; token access
  to a private Docker (FastAPI) Space; whether outbound 5432 is really blocked today
  (docs say yes; not tested).
- Neon: whether Free can restore from the 6-hour history; that a project can be created
  on 17 (the extension table lists PG17).
- Vercel: whether Hobby sign-up needs a card; any build-minute cap.
- Groq: the organization's exact limits page (needs login); whether inputs are used for
  training; whether the free plan needs a card; whether a second organization is allowed.
- Gemini: current free-tier limits.
- OpenCRE: separate data terms; whether CC0 covers quoted standards' text. Each quoted
  standard's own licence was checked on 2026-12-03: `NOTICE.md`.
- Cloudflare Quick Tunnel cost.
- Which `BAAI/bge-m3` revision built the local live index; whether `preload_from_hub`
  would be found with the Dockerfile's `HF_HOME`.
- Not measured: image size, model load time on 2 vCPU, download time, live tokens per
  mapping, storage growth per mapping.
- The parked hosted-embedding idea has its own list at the end of section 9.

## 9. Hosted query embeddings: researched, not built

Owner decision (2026-12-03): **parked.** One research pass on 2026-12-03 (no code, no
account made, no call sent). Any build still needs the owner's proof first: on 100 DEV
queries, cosine similarity to the local embeddings >= 0.99 and the same top 10 for >= 98%
of the queries.

**The idea.** The live API needs torch only to embed the query (the topic vectors are
already in Postgres). If a hosted `BAAI/bge-m3` embedded the query, a torch-free API might
fit a free host that needs no international card and can reach Neon on port 5432.

**The path that looked possible on paper** (provider pages as read on 2026-12-03):

| piece | candidate | free allowance and limits | source |
|---|---|---|---|
| query embedding | Cloudflare Workers AI `@cf/baai/bge-m3` | 10,000 neurons a day (Free and Paid plans); bge-m3 costs 1,075 neurons per million input tokens; text embeddings limited to 3,000 requests a minute; over the daily allowance calls "fail with an error"; whether sign-up needs a card: Cloudflare's marketing line "no credit card required" was seen only in a search excerpt, **not verified** | [model](https://developers.cloudflare.com/workers-ai/models/bge-m3/), [pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/), [limits](https://developers.cloudflare.com/workers-ai/platform/limits/) |
| API host | Render Free | 512 MB, 0.1 CPU, 750 instance-hours a month; spins down after 15 minutes without inbound traffic, about 1 minute to wake; outbound only ports 25, 465 and 587 blocked | [render.com/docs/free](https://render.com/docs/free) |
| API host (other) | Vercel Hobby (Python functions) | 2 GB, 1 vCPU, 300 s maximum duration; per month 4 active-CPU hours, 360 GB-hours of memory, 1M calls | [limitations](https://vercel.com/docs/functions/limitations), [Hobby](https://vercel.com/docs/plans/hobby) |
| database | Neon Free | no card; 100 CU-hours per project a month; 1 GB storage per project; scales to zero after 5 minutes (cannot be turned off on Free); port 5432 | [plans](https://neon.com/docs/introduction/plans) |

Ruled out by the research:
- Hugging Face Spaces: Docker Spaces "require a paid plan", and outbound only ports 80,
  443 and 8080, so not Neon's 5432
  ([spaces overview](https://huggingface.co/docs/hub/spaces-overview); section 2 above).
- PythonAnywhere Free: outbound through a proxy allowlist
  ([help page](https://help.pythonanywhere.com/pages/403ForbiddenError/)).
- A card is required: [Koyeb](https://koyeb.com/docs/faqs/pricing),
  [Fly.io](https://docs.fly.io/about/pricing), [Northflank](https://northflank.com/pricing),
  [Google Cloud Run](https://docs.cloud.google.com/free).
- NVIDIA's API catalog: production use needs an NVIDIA AI Enterprise licence
  ([model page](https://build.nvidia.com/baai/bge-m3.md)).
- Paid credits only: [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers/pricing),
  [DeepInfra](https://deepinfra.com/pricing), [OpenRouter](https://openrouter.ai/baai/bge-m3).
- SiliconFlow: no bge-m3 in its embeddings API
  ([API reference](https://docs.siliconflow.com/en/api-reference/embeddings/create-embeddings)). A second source for cross-checking the
proof: OVHcloud AI Endpoints `bge-m3`, usable without an account at 2 requests a minute
per IP ([catalog](https://www.ovhcloud.com/en-in/public-cloud/ai-endpoints/catalog/bge-m3/)).

**Open risks** (why the proof comes first):

1. **Pooling.** Cloudflare's response has a `pooling` field (`"mean"` or `"cls"`), and its
   docs do not say which is used. The field, and the `text` input that returns vectors,
   are in the full schema (type `Ai_Cf_Baai_Bge_M3_Output_Embedding` in the npm package
   `@cloudflare/workers-types`), not in the model page's parameter table. The local model uses CLS pooling (`1_Pooling/config.json`
   of `BAAI/bge-m3`).
2. **Input limit.** The model page says a 60,000-token context window; Cloudflare's
   [AI Search supported models](https://developers.cloudflare.com/ai-search/configuration/models/supported-models/)
   table says 512 input tokens; `truncate_inputs` defaults to `false`, so an over-long
   input errors. The local embedder cuts at 512 tokens (`compliance_mapper/embedding.py`).
3. **Weights and revision.** No provider names a revision. Locally, only the CI eval
   gate pins one (`5617a9f`, `compliance_mapper/eval_gate.py`); the live embedder loads
   `BAAI/bge-m3` without a revision, and which revision built the live index is not
   verified (section 4.4).
4. **Precision.** The provider may run fp16 or int8. That can swap ranks 10 and 11 even
   with cosine >= 0.99, so "same top 10" is the harder half of the proof.
5. **Normalization** is not stated by any provider (harmless for cosine; normalize on our
   side anyway). **Output shape**: check for dense vectors of shape `[n, 1024]`, and send
   `text`, not `query` + `contexts` (that mode returns scores, not vectors).
6. **Hosts.** Render users report card checks in Render's community forum (not linked,
   **not verified**) although Render's docs ask for none; a
   sleeping Render service takes about a minute to answer; Neon's 100 CU-hours run out if
   the app keeps the database awake all month.
7. **Not measured:** the API's memory without torch.

**What the proof would need:** a free Cloudflare account, its account id and an API token
with "Workers AI - Read" and "Workers AI - Edit", stored in `.env` only. 100 queries of at
most 512 tokens use at most 100 x 512 x 1,075 / 1,000,000 = 55.04 neurons. Run it on the DEV
split with the `exclude:<X>` variant, never TEST, and compare both the dense top 10 and the
live hybrid top 10 (the dense list feeds the RRF fusion).

**Not verified:** Cloudflare's revision, pooling, normalization, precision and real input
limit, and whether sign-up asks for a card in India; Render card checks for new accounts
(forum reports only); Vercel outbound TCP to 5432; whether idle pooled connections stop
Neon from scaling to zero.
