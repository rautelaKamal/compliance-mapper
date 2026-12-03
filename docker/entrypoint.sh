#!/bin/sh
# Container start-up for the API image (Dockerfile): make sure keys can only come from
# /app/.env, check the model cache is writable, then run the command (the image's CMD,
# or the one given to `docker run` / `docker compose run`).
#
# The app reads its keys and its API token ONLY from /app/.env
# (compliance_mapper/env_file.py), never from the environment. docker compose mounts
# the repo's .env read-only over /app/.env; the image's own /app/.env is empty.
# Keys are never copied from environment variables into /app/.env (owner, 2026-12-03:
# D3 "no"; docs/DOCKER.md, "Keys"). So this script only removes the KEY_NAMES from the
# app's environment, naming each one that was set. Values are never printed.
# Without a mounted .env, the API refuses to start (it has no MAPPER_API_TOKEN).

# Stop at the first failing command, and treat an unset variable as an error.
set -eu

ENV_FILE=/app/.env
# Names that must never reach the app from the environment: the API token, the LLM keys,
# the Gemini fallback switch and the LangSmith settings of .env.example.
KEY_NAMES="MAPPER_API_TOKEN GROQ_API_KEY GEMINI_API_KEY LIVE_GEMINI_FALLBACK LIVE_TRACING LANGSMITH_API_KEY LANGSMITH_PROJECT LANGSMITH_ENDPOINT"

say() {
    # A status line on stderr, like the app's own "[live] ..." lines.
    echo "[entrypoint] $1" >&2
}

if [ -s "$ENV_FILE" ]; then
    say "using $ENV_FILE as it is"
else
    say "$ENV_FILE is empty: mount the repo's .env (docker compose does)"
fi
for name in $KEY_NAMES; do
    if [ -n "$(printenv "$name" || true)" ]; then
        say "ignoring $name from the environment: keys come only from $ENV_FILE"
    fi
    unset "$name"
done

# The model (about 2 GB) is downloaded into HF_HOME on the first POST /map. Fail now,
# with a clear message, rather than on that request.
if [ ! -w "$HF_HOME" ]; then
    say "HF_HOME ($HF_HOME) is not writable by user $(id -u): the model download would fail"
    exit 1
fi

# Replace this shell by the command, so the command itself receives the stop signal
# (a shell left in between would not pass it on).
exec "$@"
