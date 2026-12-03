# Docker (week 4)

The live HTTP API (`compliance_mapper/api.py`, [docs/API.md](API.md)) as a Docker image,
run next to the existing Postgres service with `docker compose`, and built in CI.

| file | what it is |
|---|---|
| `Dockerfile` | the API image: Python 3.12 slim, uv, the `embed` + `llm` + `api` extras, non-root user (uid 1000) |
| `.dockerignore` | an allowlist: only `pyproject.toml`, `uv.lock`, `README.md`, `compliance_mapper/`, `scripts/`, `migrations/`, `docker/` reach the builder; never `.env` |
| `docker/entrypoint.sh` | start-up: prepares `/app/.env` (see [Keys](#keys)), checks the model cache is writable, runs the command |
| `docker-compose.yml` | `db` (unchanged) + `api` (new, behind the `api` profile) |
| `.github/workflows/docker.yml` | CI: builds the image, never pushes, no secrets, no model download |

The `api` service is behind a compose **profile**: a plain `docker compose up -d --wait`
(README, CI) still starts only the database and never builds this image.

## Build and run (in this order)

```bash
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

# Logs, and stop (the volumes, with the data and the model cache, are kept).
docker compose --profile api logs -f api
docker compose --profile api down
```

`docker compose run api ...` does not need `--profile api`: naming the service is enough,
and it starts `db` first (its `depends_on`).

### One-time setup: migrations and the live index

The API checks both at start and stops with a clear message if either is missing
(`compliance_mapper/live_wiring.py`, `check_database`). Neither is run at every start.

- **Migrations**: `docker compose run --rm api python -m scripts.migrate`. Safe to repeat:
  it applies only what is missing and says "up to date" otherwise.
- **Live index**: build it **from the host**, as before:
  `uv run python -m scripts.embed_topics --live`. The compose `db` service is the same
  database on `localhost:5433`, with the same `pgdata` volume, so an index built in week 3
  is already there. On the host the model runs on MPS and the report lands in
  `results/embed_live-all-standards.json`, where it belongs.

  Inside the container it would run on the CPU in fp32 (Linux has no MPS), more slowly and
  with about twice the memory of fp16. It would also fail to write its report: `/app/results`
  is not in the image and `/app` is read-only for the app user. The report is written
  after the index is stored. If you must build it in the container, mount the repo's
  `results/` for the report:
  `docker compose run --rm -v ./results:/app/results api python -m scripts.embed_topics --live`
  (not tried).

### The first `POST /map` is slow

The image holds no model weights. On the first `POST /map` the API downloads `BAAI/bge-m3`
(about 2 GB, see the README) into the `hf-cache` volume (`HF_HOME=/home/app/.cache/huggingface`),
then loads it. That request takes much longer than later ones; the download comes on top of
the model loading that the README already describes. Later requests, and later restarts
of the container, reuse the cached download. `docker compose down -v` deletes the cache
(and the database volume): avoid `-v`.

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
- **A platform that gives secrets as environment variables** (the deploy plan: a Hugging
  Face Space, whose secrets are environment variables at run time). **Off by default**: only
  when `COMPLIANCE_MAPPER_KEYS_FROM_ENV=yes` is set does `docker/entrypoint.sh` take the
  empty `/app/.env` and write into it only these names, if set: `GROQ_API_KEY`, `GEMINI_API_KEY`, `LIVE_TRACING`, `LANGSMITH_API_KEY`,
  `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT`. It prints names, never values, refuses a
  value containing a newline, and leaves every other variable alone.
- **Neither** (an empty `/app/.env` and no opt-in): keys set in the environment are
  ignored, the entrypoint names each one it ignores, and `/app/.env` stays empty.
- In every case the entrypoint then **removes those six names from the app's environment**,
  so the app only sees them through `/app/.env`. With a mounted `.env`, a key also set in
  the environment is ignored, and the entrypoint says so.

> **Decision for the owner.** The platform path bends the project rule "keys only from
> `.env`, never from the shell". That rule exists so the owner's shell keys for other
> projects are never used. In a container the environment is not the owner's shell: it
> holds exactly what the platform was given. The allowlist means no other variable, such
> as a `GOOGLE_API_KEY`, can become a key. Until the owner agrees, the copy stays off: it
> runs only with `COMPLIANCE_MAPPER_KEYS_FROM_ENV=yes`, which nothing in this repo sets.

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
  restarts" (a paid Storage Bucket keeps data). So the model is downloaded again after
  every restart; free Spaces also sleep when unused.
- **Exposure**: the API has no login (docs/API.md). Anyone who can reach a public Space
  can call `POST /map` (spending the Groq quota) and save review decisions.

## Not verified (no image was built)

The lead runs the builds. These were checked on paper only:

- the image builds, and its size;
- a new `hf-cache` volume takes the owner (uid 1000) of the image folder it is mounted
  on. Docker's docs say a new volume gets the folder's contents, but say nothing about
  ownership. If it does not, the entrypoint stops with "HF_HOME ... is not writable".
- the CI job fits the runner's disk (see CI above);
- `uv sync --locked --no-install-project` with only `pyproject.toml` and `uv.lock` mounted
  (as in uv's example project) passes the lock check for this project;
- the container variant of the live-index build (`-v ./results:/app/results`).

The entrypoint's logic was tested on the host against a scratch copy, with fake values,
covering:
- the default (no `.env`, no opt-in): keys in the environment ignored and removed;
- with `COMPLIANCE_MAPPER_KEYS_FROM_ENV=yes`: writing only the allowed names, and removing
  them from the environment;
- leaving a non-empty `.env` alone;
- refusing a value with a newline;
- an empty `.env` when there are no keys;
- an unwritable `HF_HOME`.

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
