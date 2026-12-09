# syntax=docker/dockerfile:1
# The line above picks the current stable Dockerfile syntax (needed for RUN --mount and
# COPY --chmod below) without depending on the BuildKit version installed.
#
# The API image: the live HTTP API (compliance_mapper/api.py) with the three extras it
# needs. What it is, how to build and run it, and why each choice: docs/DOCKER.md.
# No model weights are in the image or downloaded by it: the live service runs step 6b's
# fine-tuned bge-m3 (seed 1, private weights), fetched once on the host with the read
# token from .env and mounted read-only at /app/data/models (docker-compose.yml). The
# app checks the pinned SHA-256 before loading it (compliance_mapper/live_model.py).

# Official Python 3.12 image, Debian 13 "trixie", slim variant. No compiler is needed:
# every package in uv.lock ships as a wheel. The Debian name is in the tag so a new
# Debian release cannot change the base silently.
FROM python:3.12-slim-trixie

# A non-root user with user id 1000. Hugging Face Docker Spaces run the container as
# uid 1000, and nothing in the app needs root.
RUN useradd --create-home --uid 1000 app

# uv settings for the two `uv sync` steps below:
# - UV_COMPILE_BYTECODE: write the .pyc files now, so start-up does not compile them;
# - UV_LINK_MODE=copy: copy files out of uv's cache (the cache is a separate mount, and
#   hard links cannot cross file systems);
# - UV_PYTHON_DOWNLOADS=0: never download a Python, use this image's own 3.12.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

# /app is the repo root inside the image. The code finds .env and migrations/ next to
# its own source (config.REPO_ROOT), so the project stays an editable install here.
WORKDIR /app

# Step 1: the dependencies only, not the project. This layer is rebuilt only when
# pyproject.toml or uv.lock change, so a code change does not reinstall torch.
# - uv is bind-mounted from its official image (pinned to the uv version that wrote
#   uv.lock) for this command only, so the uv binary never ends up in the image;
# - uv's download cache is a build cache mount: reused between builds, not in the image;
# - --locked: stop if uv.lock does not match pyproject.toml (never re-resolve);
# - --no-dev: no pytest, ruff, mypy;
# - extras: embed (sentence-transformers, torch), llm (LangChain clients), api (FastAPI,
#   LangGraph, uvicorn, MCP). Keep this list the same as in step 2.
RUN --mount=from=ghcr.io/astral-sh/uv:0.13.8,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project \
        --extra embed --extra llm --extra api

# Step 2: the project itself. Only what the API and its one-time setup commands need:
# the package, scripts/ (migrate, embed_topics), migrations/ (the SQL), and README.md
# (pyproject.toml names it, and the build backend checks it exists). Copied as root, so
# the running app cannot change its own code.
COPY pyproject.toml uv.lock README.md ./
COPY compliance_mapper ./compliance_mapper
COPY scripts ./scripts
COPY migrations ./migrations
RUN --mount=from=ghcr.io/astral-sh/uv:0.13.8,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev \
        --extra embed --extra llm --extra api

# Where huggingface_hub (used by sentence-transformers) keeps downloaded models.
ENV HF_HOME=/home/app/.cache/huggingface

# The only two places the app user may write:
# - HF_HOME, for Hugging Face libraries' own small files (no model is downloaded:
#   HF_HUB_OFFLINE below);
# - /app/.env, created empty here (mode 600: only its owner reads it). docker compose
#   mounts the real .env over it. Nothing fills it from environment variables (D3 "no",
#   docs/DOCKER.md "Keys"): without a mounted .env the API refuses to start.
RUN mkdir -p "$HF_HOME" \
    && chown -R app:app /home/app/.cache \
    && touch /app/.env \
    && chown app:app /app/.env \
    && chmod 600 /app/.env

# The start-up script (docs/DOCKER.md). --chmod makes it executable whatever its mode
# in git.
COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/entrypoint.sh

# - PATH: the virtual environment first, so `python` is the one with every dependency
#   (no `uv run` at run time; uv is not in the image);
# - PYTHONUNBUFFERED: log lines appear at once, and are not lost if the process dies;
# - HF_HUB_DISABLE_TELEMETRY: Hugging Face libraries send no usage data;
# - HF_HUB_OFFLINE: Hugging Face libraries never reach the Hub, so the container cannot
#   download a model (the fine-tuned one is mounted, docs/DOCKER.md);
# - PORT: the port the API listens on; 7860 is what Hugging Face Docker Spaces expect.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_OFFLINE=1 \
    PORT=7860

USER app

# Documents the default port only; publishing it is up to `docker run -p` / compose.
EXPOSE 7860

# The entrypoint prepares /app/.env, then runs the command below (or the one given to
# `docker run` / `docker compose run`, which replaces it).
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]

# Serve the API on all interfaces of the container (127.0.0.1 would be unreachable from
# outside it) on $PORT. `sh -c` expands $PORT; `exec` makes Python replace the shell, so
# it gets the stop signal directly and closes its database connections cleanly.
CMD ["sh", "-c", "exec python -m compliance_mapper.api --host 0.0.0.0 --port \"$PORT\""]
