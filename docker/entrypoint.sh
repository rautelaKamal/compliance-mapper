#!/bin/sh
# Container start-up for the API image (Dockerfile): prepare /app/.env, check the model
# cache is writable, then run the command (the image's CMD, or the one given to
# `docker run` / `docker compose run`).
#
# The app reads its keys ONLY from /app/.env (compliance_mapper/env_file.py), never
# from the environment. Two ways to provide that file:
#
# 1. docker compose mounts the local .env read-only over /app/.env. The file is not
#    empty, so it is used exactly as it is: nothing is written.
# 2. A hosting platform that hands secrets over as environment variables (the deploy
#    plan). ONLY if COMPLIANCE_MAPPER_KEYS_FROM_ENV=yes: the image's /app/.env is empty,
#    so the names in ALLOWED_NAMES that are set are written into it. Nothing else is
#    ever copied. OWNER DECISION PENDING (docs/DOCKER.md, "Keys"): this bends the project
#    rule "keys only from .env, never from the shell", so it is off unless asked for.
#
# Without either, the keys in the environment are ignored and /app/.env stays empty.
# In every case the ALLOWED_NAMES are then removed from the app's environment, so the
# app only ever sees them through /app/.env. Every other variable is left alone.
# Values are never printed, only names.

# Stop at the first failing command, and treat an unset variable as an error.
set -eu

ENV_FILE=/app/.env
# The only names ever copied: the LLM keys and the LangSmith settings of .env.example.
ALLOWED_NAMES="GROQ_API_KEY GEMINI_API_KEY LIVE_TRACING LANGSMITH_API_KEY LANGSMITH_PROJECT LANGSMITH_ENDPOINT"
# A newline, to refuse values that would break the KEY=VALUE format of .env.
NEWLINE='
'

say() {
    # A status line on stderr, like the app's own "[live] ..." lines.
    echo "[entrypoint] $1" >&2
}

drop_env_keys() {
    # Remove the ALLOWED_NAMES from the environment, naming each one that was set and why
    # it is not used ($1). Values are never printed.
    for name in $ALLOWED_NAMES; do
        if [ -n "$(printenv "$name" || true)" ]; then
            say "ignoring $name from the environment: $1"
        fi
        unset "$name"
    done
}

if [ -s "$ENV_FILE" ]; then
    # Case 1: a non-empty .env (mounted by docker compose). Use it, write nothing.
    say "using $ENV_FILE as it is"
    drop_env_keys "keys come from $ENV_FILE"
elif [ "${COMPLIANCE_MAPPER_KEYS_FROM_ENV:-no}" != "yes" ]; then
    # The default: no .env and no opt-in. Keys never come from the environment.
    drop_env_keys "mount a .env (or set COMPLIANCE_MAPPER_KEYS_FROM_ENV=yes, docs/DOCKER.md)"
    say "no keys copied; $ENV_FILE stays empty"
else
    # Case 2 (opted in): the image's empty .env. Collect the allowed names that are set,
    # then write the file once (a failure half-way leaves it empty, never half-written).
    content=""
    for name in $ALLOWED_NAMES; do
        value=$(printenv "$name" || true)
        if [ -n "$value" ]; then
            case $value in
                *"$NEWLINE"*)
                    say "$name contains a newline: refusing to start"
                    exit 1
                    ;;
            esac
            content="$content$name=$value$NEWLINE"
            say "copying $name into $ENV_FILE"
        fi
        unset "$name"
    done
    if [ -n "$content" ]; then
        printf '%s' "$content" > "$ENV_FILE"
    else
        say "no keys in the environment; $ENV_FILE stays empty"
    fi
fi

# The model (about 2 GB) is downloaded into HF_HOME on the first POST /map. Fail now,
# with a clear message, rather than on that request.
if [ ! -w "$HF_HOME" ]; then
    say "HF_HOME ($HF_HOME) is not writable by user $(id -u): the model download would fail"
    exit 1
fi

# Replace this shell by the command, so the command itself receives the stop signal
# (a shell left in between would not pass it on).
exec "$@"
