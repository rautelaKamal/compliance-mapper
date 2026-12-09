# Docker (week 4)

The live HTTP API (`compliance_mapper/api.py`, [docs/API.md](API.md)) as a Docker image,
run next to the existing Postgres service with `docker compose`, and built in CI.

| file | what it is |
|---|---|
| `Dockerfile` | the API image: Python 3.12 slim, uv, the `embed` + `llm` + `api` extras, non-root user (uid 1000) |
| `.dockerignore` | an allowlist: only `pyproject.toml`, `uv.lock`, `README.md`, `compliance_mapper/`, `scripts/`, `migrations/`, `docker/` reach the builder; never `.env` |
| `docker/entrypoint.sh` | start-up: prepares `/app/.env` (see [Keys](#keys)), runs the command |
| `docker-compose.yml` | `db` (unchanged) + `api` (new, behind the `api` profile) |
| `.github/workflows/docker.yml` | CI: builds the image, never pushes, no secrets, no model download |

The `api` service is behind a compose **profile**: a plain `docker compose up -d --wait`
(README, CI) still starts only the database and never builds this image.

## Build and run (in this order)

```bash
# 0. On the host, once: the fine-tuned model (read token HF_TOKEN from .env) and the live
#    index built with it (see the next section). Compose mounts ./data/models for every
#    `run` and `up`, so without it even step 2 fails ("bind source path does not exist").
uv run python -m scripts.fetch_step6_model --seed 1
uv run python -m scripts.embed_topics --live \
  --model-path data/models/step6-seed1 --model-name step6-seed1

# 1. Build the image (heavy: torch, see "Image size" below). Compose names it after the
#    project and the service.
docker compose build api

# 2. One-time setup, only if this database does not have it yet (see the next section).
docker compose run --rm api python -m scripts.migrate

# 3. Start db + api; --wait returns when both pass their healthchecks.
docker compose --profile api up -d --wait

# 4. Use it (the host port 8000 is bound to 127.0.0.1 only).
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/map -H 'content-type: application/json' \
  -d '{"query": "All admin logins need an OTP"}'

# Logs, and stop (the database volume is kept).
docker compose --profile api logs -f api
docker compose --profile api down
```

`docker compose run api ...` does not need `--profile api`: naming the service is enough,
and it starts `db` first (its `depends_on`).

### One-time setup: the model, migrations and the live index

The API checks all three at start and stops with a clear message if one is missing
(`compliance_mapper/live_wiring.py`: `live_embedding`, `check_database`). None is
run at every start.

- **Model** (owner, 2026-12-09: the live service runs step 6b, whose embedding model is
  the fine-tuned bge-m3 of seed 1, private weights): fetch it **on the host**, once, with
  the read token `HF_TOKEN` from `.env`:
  `uv run python -m scripts.fetch_step6_model --seed 1`. It checks the training manifest
  and every file's SHA-256, then puts the model in `data/models/step6-seed1/`
  (gitignored). Compose mounts `./data/models` read-only at `/app/data/models`
  (`create_host_path: false`: without the folder, `up` fails instead of mounting an empty
  one). At start the app checks the pinned SHA-256 of the weights and every file against
  the manifest (`compliance_mapper/live_model.py`), and stops, naming the fetch command,
  if they differ. The image sets `HF_HUB_OFFLINE=1` and the entrypoint drops `HF_TOKEN`
  from the environment, so the container never downloads a model.

  **The image runs the fine-tuned model only.** `LIVE_EMBEDDING=base` in `.env` (the public
  `BAAI/bge-m3`, for a clone without the owner's token; README, "Which embedding model")
  needs that model in a Hugging Face cache, and the container has none and never
  downloads, so the API stops at start and says so. Run the base model with `uv` on the
  host instead (`docs/API.md`, "How to run"). Leave `LIVE_EMBEDDING` empty or set it to
  `finetuned` for Docker.

- **Migrations**: `docker compose run --rm api python -m scripts.migrate`. Safe to repeat:
  it applies only what is missing and says "up to date" otherwise.
- **Live index**: build it **from the host**, with the same fine-tuned model:
  `uv run python -m scripts.embed_topics --live --model-path data/models/step6-seed1 --model-name step6-seed1`.
  It accepts only seed 1's pinned weights. The compose `db` service is the same database
  on `localhost:5433`, with the same `pgdata` volume, so an index built on the host is
  already there. On the host the model runs on MPS and the report lands in
  `results/embed_step6-seed1_live-all-standards.json`, where it belongs. (The base
  model's week-3 index, `results/embed_live-all-standards.json`, stays in the database
  under `BAAI/bge-m3`; the live service reads it only with `LIVE_EMBEDDING=base`, outside
  Docker.)

  Inside the container it would run on the CPU in fp32 (Linux has no MPS), more slowly and
  with about twice the memory of fp16. It would also fail to write its report: `/app/results`
  is not in the image and `/app` is read-only for the app user. The report is written
  after the index is stored. If you must build it in the container, mount the repo's
  `results/` for the report:
  `docker compose run --rm -v ./results:/app/results api python -m scripts.embed_topics --live ...`
  (not tried; `HF_HUB_OFFLINE` does not matter here, the model is the mounted folder).

### The first `POST /map` is slow

The image holds no model weights. On the first `POST /map` the API loads the fine-tuned
model from the mounted `/app/data/models/step6-seed1` (checked at start, see above). That
request takes longer than later ones; nothing is downloaded. On the host, loading it took
10.8 s on MPS (`model_load_seconds` in
`results/embed_step6-seed1_live-all-standards.json`); in the container (CPU, fp32) it took
65.7 s, with a peak of 3.2 GB of memory (the 2026-12-09 check below). Docker Desktop's VM
on the laptop has 4.1 GB (`docker info`), shared with `db`, so close other containers
before a session.

Memory: in the container the model runs on the CPU in fp32. Docker Desktop on the 8 GB
laptop runs containers in a VM with its own memory limit (Docker Desktop, Settings,
Resources), and `db` + `api` with the model loaded must fit in it. `docker stats` shows
each container's memory use.

The live index was embedded on the host (MPS, fp16) and the container embeds queries on
the CPU (fp32), so similarity scores can differ slightly from the host-run API. The live
service is not scored, so no eval number is affected.

## Keys

The app reads its keys **only** from `/app/.env` (`compliance_mapper/env_file.py`); only
`DATABASE_URL` comes from the environment (`compliance_mapper/config.py`). The image holds
an empty `/app/.env` (owned by the app user, mode 600). `.dockerignore` keeps the real
`.env` out of every build.

- **docker compose**: the repo's `.env` is bind-mounted read-only over `/app/.env`. If
  `./.env` is missing, `up` fails (`create_host_path: false`) instead of Docker creating an
  empty folder named `.env`. The compose file sets no key, and uses no `${...}`
  interpolation, so compose never copies a value out of `.env`.
- **Never from environment variables** (owner, 2026-12-03: D3 "no"). The entrypoint
  copies nothing into `/app/.env`. It removes these names from the app's environment,
  naming each one that was set (never its value): `MAPPER_API_TOKEN`, `GROQ_API_KEY`,
  `GEMINI_API_KEY`, `LIVE_GEMINI_FALLBACK`, `LIVE_EMBEDDING`, `LIVE_TRACING`,
  `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT`, `HF_TOKEN`. Every other
  variable is left alone.
- **`HF_TOKEN`**: the container never uses it (the model is mounted, `HF_HUB_OFFLINE=1`),
  but the whole `.env` is mounted, so the read token is readable inside the container's
  `/app/.env`. It can only read the owner's private model repo.
- **No `.env` mounted**: `/app/.env` stays empty and the API refuses to start, because it
  has no `MAPPER_API_TOKEN` (docs/API.md). Commands that do not start the API (the CI
  checks, `id -u`) still run.

The live service still refuses to start while any of `llm_client.BLOCKED_ENV_VARS` is set.
The compose file sets none of them; a platform must not set them either.

## Image size: CPU-only torch on Linux

PyPI's torch wheels for Linux are GPU builds that pull in the NVIDIA CUDA libraries
(`nvidia-*`, `cuda-*`, `triton`), which the image never uses: it runs on the CPU. So
`pyproject.toml` takes torch on Linux from PyTorch's CPU index (`[tool.uv.sources]` with
the marker `sys_platform == 'linux'`, an `explicit` index named `pytorch-cpu`), as in
[uv's PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/). `uv.lock`
now holds `torch 2.15.0+cpu` wheels for Linux x86_64 and aarch64 (so an arm64 build on
the M1 works too) and no `nvidia-*`, `cuda-*` or `triton` packages. The Mac keeps PyPI's
torch 2.15.0, the same wheel as before, so the scored setup does not change.

## CI (`.github/workflows/docker.yml`)

On every pull request and every push to `main`:

1. Buildx (docker-container driver) builds the image from the checked-out files
   (`.dockerignore` applies), with layers cached in the GitHub Actions cache
   (`type=gha`). Nothing is pushed.
2. Two checks run in the built image, through the entrypoint. First, the user id is 1000.
   Second, `compliance_mapper.api`, `compliance_mapper.live_wiring` and
   `sentence_transformers` import. No database, no keys, no model download, no network.

Limits to know (GitHub's docs):

- **Disk**: a standard Linux runner has 14 GB of SSD. The build holds uv's download cache,
  the installed packages, the layer export and the loaded image at the same time. CPU-only
  torch (above) keeps the CUDA libraries out of all of these. The `df -h /` lines show the
  free space before and after.
- **Cache**: 10 GB per repository by default. GitHub evicts the least recently used
  entries above that, and its docs also say usage beyond 10 GB is billed. The owner
  should check the repository's Actions cache usage after the first runs.

## Hugging Face Space: what the docs say (deploy plan, not done here)

From the Hugging Face docs, read on 2026-12-03. These shape the deploy plan more than the
Dockerfile does. The deploy plan itself, with the same two blockers (cost, outbound ports),
is [docs/DEPLOY.md](DEPLOY.md).

- **Port**: Docker Spaces expect the app on `app_port` (default 7860); the image listens on
  `$PORT`, default 7860.
- **User**: the container runs with user id 1000; the image's user is uid 1000.
- **Secrets**: exposed to the container as environment variables at run time; see
  [Keys](#keys).
- **Cost**: "Gradio and Docker Spaces run on compute and require a paid plan to create"
  (PRO for personal accounts). The free CPU Basic hardware has no hourly cost, but a
  Docker Space needs that plan. That conflicts with "everything free, no credit card":
  **owner decision**.
- **Outbound network**: "you can make requests through the standard HTTP and HTTPS ports
  (80 and 443) along with port 8080. Any requests going to other ports will be blocked."
  A Postgres on port 5432 elsewhere would be unreachable from the Space: **the deploy plan
  needs a database it can reach on those ports**, or another host.
- **Disk**: not persistent; "The data written on disk is lost whenever your Docker Space
  restarts" (a paid Storage Bucket keeps data). The image as built cannot fetch the
  private fine-tuned model itself (`HF_HUB_OFFLINE=1`, `HF_TOKEN` removed from the
  environment, `/app` not writable), and a Space has no host folder to mount, so a Space
  would need a different design; free Spaces also sleep when unused.
- **Exposure**: every endpoint but `/health` needs the API token (D2, docs/API.md), but
  anyone holding the token can call `POST /map` (spending the Groq quota) and save
  review decisions.

## Not verified (no image was built)

The lead runs the builds. These were checked on paper only:

- the image builds, and its size;
- the CI job fits the runner's disk (see CI above);
- `uv sync --locked --no-install-project` with only `pyproject.toml` and `uv.lock` mounted
  (as in uv's example project) passes the lock check for this project;
- the container variant of the live-index build (`-v ./results:/app/results`).

The entrypoint's logic was tested on the host against a scratch copy, with fake values,
covering:
- an empty `.env`: keys and the token set in the environment are named, removed, and
  never written; other variables are kept;
- a non-empty `.env`: used as it is, and a key also set in the environment is removed.

Checked on 2026-12-09, after the switch to step 6b (lead, one-off commands, no API start,
no LLM call): `docker compose build api` built the image; in
`docker compose run --rm --no-deps api`, `HF_HUB_OFFLINE` was `1`, `HF_TOKEN` was not in
the environment, the mounted seed-1 folder passed `live_model.live_model_problems()`, and
writing to `/app/data/models` failed (read-only mount). Then, to repeat:

```bash
docker compose run --rm --no-deps api python -c "
import time, resource
from compliance_mapper import live_model as m
t = time.time(); folder = m.require_live_model(); print('check', round(time.time() - t, 1))
t = time.time(); e = m.load_live_embedder(folder, 4); print('load', round(time.time() - t, 1))
print(e.embed(['All admin logins need an OTP']).shape,
      round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), 'MB peak')"
```

It printed: the check (pins and manifest, read through the bind mount) 7.8 s, inside the
healthcheck's 30 s `start_period`; the model load 65.7 s, offline; one query embedded as
`(1, 1024)`; peak RSS 3207 MB.

Checked again on 2026-12-09, after the `LIVE_EMBEDDING` switch (`docker compose build api`,
then `docker compose run --rm --no-deps api python -c ...`, with a made-up env file saying
`LIVE_EMBEDDING=base` passed to `live_wiring.live_embedding`, never the real `.env`):
`HF_HUB_OFFLINE` was `1`, `model_in_hf_cache('BAAI/bge-m3')` was `False`, and the start
stopped with "BAAI/bge-m3 is not in the local Hugging Face cache. ... In Docker, use
LIVE_EMBEDDING=finetuned: the image never downloads a model".

The `hf-cache` volume of the old setup (base `BAAI/bge-m3`, downloaded on the first
`POST /map`) was removed on 2026-12-09 (owner decision). The stopped `api` container of
that setup still mounted it, so it was removed first (`docker rm compliance-mapper-api-1`;
compose creates the container again from the current file on the next `up`), then
`docker volume rm compliance-mapper_hf-cache`. The `pgdata` volume (the database) was not
touched.

`docker compose config` validates the compose file with and without the `api` profile.

## Sources

- uv in Docker: <https://docs.astral.sh/uv/guides/integration/docker/>, and the example
  project it links: <https://github.com/astral-sh/uv-docker-example> (`Dockerfile`,
  `multistage.Dockerfile`)
- uv and PyTorch: <https://docs.astral.sh/uv/guides/integration/pytorch/>; sources and
  markers: <https://docs.astral.sh/uv/concepts/projects/dependencies/>; indexes:
  <https://docs.astral.sh/uv/concepts/indexes/>
- Dockerfile reference: <https://docs.docker.com/reference/dockerfile/>
- Build context and `.dockerignore`: <https://docs.docker.com/build/concepts/context/>
- Volumes: <https://docs.docker.com/engine/storage/volumes/>; bind mounts:
  <https://docs.docker.com/engine/storage/bind-mounts/>
- Compose: <https://github.com/compose-spec/compose-spec> (`workload_spec.md`:
  `depends_on`, `healthcheck`, `ports`; `container_spec.md`: volumes,
  `create_host_path`, `init`, `pull_policy`; `build.md`); profiles:
  <https://docs.docker.com/compose/how-tos/profiles/>; interpolation and `.env`:
  <https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/>
- GitHub Actions cache for Docker builds: <https://docs.docker.com/build/ci/github-actions/cache/>;
  <https://github.com/docker/build-push-action>; docker-container driver:
  <https://docs.docker.com/build/builders/drivers/docker-container/>
- GitHub runners: <https://docs.github.com/en/actions/reference/runners/github-hosted-runners>;
  cache limits: <https://docs.github.com/en/actions/reference/workflows-and-actions/dependency-caching>
- Hugging Face Docker Spaces: <https://huggingface.co/docs/hub/spaces-sdks-docker>,
  <https://huggingface.co/docs/hub/spaces-config-reference>,
  <https://huggingface.co/docs/hub/spaces-overview>; `HF_HOME`:
  <https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables>
