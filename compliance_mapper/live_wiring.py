"""Wire the real live service together: database, embedder, LLM calls, tracing, workflow.

The HTTP API (compliance_mapper/api.py) and the MCP server (compliance_mapper/mcp_server.py)
call build_live_services() in their main() functions. It needs Postgres with both
migrations applied and the live index built, the embedding model, and a Groq key in the
repo's .env. A test passes a fake embedder and fake LLM calls instead
(tests/test_live_wiring.py), so the whole path runs without a model or a network.

What it builds, in order:
1. refuses to start while a shell variable could redirect the prompts or switch on
   LangSmith's global tracing (the same guard as the scored runs; live tracing is opt-in
   through .env only, compliance_mapper/tracing.py);
2. two connection pools: one for our own SQL (tuple rows), one for LangGraph's
   checkpointer (it needs dict rows and prepare_threshold=0), and checks the database is
   ready (migrations applied, live index present);
3. the LLMs: Groq openai/gpt-oss-120b (the scored model), then gemini-3.6-flash as the
   live-only fallback if GEMINI_API_KEY is in .env;
4. the workflow with retrieve (step 1b over the live index), verify (step 4's prompt),
   the auto-accept threshold from config (None: every mapping is reviewed), the topic
   check, the Postgres checkpointer, the decision store and the tracing callbacks.
Status lines go to stderr: the MCP server's stdout carries its protocol messages.
"""

import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from compliance_mapper import config, env_file
from compliance_mapper.db import Connection, applied_migrations
from compliance_mapper.decisions import PostgresDecisionStore
from compliance_mapper.embedding import BgeM3Embedder, Embedder
from compliance_mapper.live import (
    NamedLlm,
    make_retrieve,
    make_texts,
    make_topic_exists,
    make_topic_lookup,
    make_verify,
    require_live_index,
)
from compliance_mapper.live_models import MappingWorkflow, TopicLookup
from compliance_mapper.llm_client import KEY_NAMES, MODELS, blocked_env_vars_set, make_llm_call
from compliance_mapper.tracing import live_callbacks
from compliance_mapper.workflow import LangGraphWorkflow

REQUIRED_MIGRATIONS = ("001_core.sql", "002_mappings.sql")
POOL_MAX_SIZE = 4  # a few concurrent requests; the 8 GB laptop is the real limit


@dataclass
class LiveServices:
    """What a live entry point needs: the workflow, the topic lookup, and how to close."""

    workflow: MappingWorkflow
    topic_lookup: TopicLookup
    close: Callable[[], None]


def say(message: str) -> None:
    """A status line on stderr (never stdout: the MCP server talks over stdout)."""
    print(f"[live] {message}", file=sys.stderr, flush=True)


def refuse_blocked_env() -> None:
    """Stop if a shell variable could send the prompts elsewhere or trace them globally.

    The same list as the scored runs (llm_client.BLOCKED_ENV_VARS). Live tracing does not
    need any of them: it is switched on in .env (compliance_mapper/tracing.py).
    """
    blocked = blocked_env_vars_set(os.environ)
    if blocked:
        raise SystemExit(
            f"refusing to start: unset {', '.join(blocked)} (they could redirect the prompts "
            "or trace every LLM call); live tracing is switched on in .env instead"
        )


def check_database(conn: Connection, model_name: str) -> None:
    """Stop with a clear message unless the migrations are applied and the live index exists.

    On a database never migrated, schema_migrations itself does not exist yet, so its
    existence is checked first (to_regclass gives NULL for a missing table).
    """
    row = conn.execute("SELECT to_regclass('schema_migrations')").fetchone()
    applied = applied_migrations(conn) if row is not None and row[0] is not None else set()
    missing = [m for m in REQUIRED_MIGRATIONS if m not in applied]
    if missing:
        raise SystemExit(f"migrations {missing} not applied: run uv run python -m scripts.migrate")
    require_live_index(conn, model_name)


def live_llms() -> list[NamedLlm]:
    """Groq (the scored model) first, then Gemini as the live-only fallback if its key is set.

    Keys come only from the repo's .env. The Groq key is required; without a Gemini key
    the service runs with no fallback, and says so.
    """
    llms = [_named("groq", env_file.read_key(KEY_NAMES["groq"]))]
    values = env_file.parse_env_text(env_file.ENV_FILE.read_text(encoding="utf-8"))
    gemini_key = values.get(KEY_NAMES["gemini"], "")
    if gemini_key:
        llms.append(_named("gemini", gemini_key))
    else:
        say(f"{KEY_NAMES['gemini']} not in .env: no fallback LLM")
    return llms


def _named(provider: str, api_key: str) -> NamedLlm:
    """("<provider>/<model>", the call) for one provider's pinned model."""
    model = MODELS[provider]
    return f"{provider}/{model}", make_llm_call(provider, model, api_key)


def open_pool(url: str, kwargs: dict[str, Any]) -> ConnectionPool[Any]:
    """Open a small connection pool and wait until it has a connection."""
    pool: ConnectionPool[Any] = ConnectionPool(
        url, kwargs=kwargs, min_size=1, max_size=POOL_MAX_SIZE, open=False
    )
    pool.open(wait=True)
    return pool


def build_live_services(
    url: str | None = None,
    embedder: Embedder | None = None,
    model_name: str | None = None,
    llms: Sequence[NamedLlm] | None = None,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> LiveServices:
    """Build the real services; every argument left as None gets the real default.

    Defaults: the database from config.database_url(), BAAI/bge-m3 (loaded now, so the
    first request is not slow), Groq + optional Gemini from .env, and the tracing
    callbacks from .env (an empty list unless LIVE_TRACING=on).
    """
    refuse_blocked_env()
    url = url or config.database_url()
    model_name = model_name or config.embed_model_name()
    pool = open_pool(url, {"autocommit": True})
    checkpoint_pool = open_pool(
        url, {"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0}
    )

    def close() -> None:
        """Close both pools (the API and the MCP server call this when they stop)."""
        pool.close()
        checkpoint_pool.close()

    try:
        with pool.connection() as conn:
            check_database(conn, model_name)
        checkpointer = PostgresSaver(checkpoint_pool)
        checkpointer.setup()
        if embedder is None:
            say(f"loading {model_name} ...")
            embedder = BgeM3Embedder(model_name=model_name, batch_size=config.embed_batch_size())
        llms = list(llms) if llms is not None else live_llms()
        callbacks = callbacks if callbacks is not None else live_callbacks()
        say(f"LLMs in order: {[name for name, _call in llms]}; tracing: {bool(callbacks)}")
        say(f"auto-accept threshold: {config.LIVE_AUTO_ACCEPT_THRESHOLD} (None: all reviewed)")
        workflow = LangGraphWorkflow(
            retrieve=make_retrieve(pool.connection, embedder, model_name),
            verify=make_verify(make_texts(pool.connection, model_name), llms),
            threshold=config.LIVE_AUTO_ACCEPT_THRESHOLD,
            topic_exists=make_topic_exists(pool.connection),
            checkpointer=checkpointer,
            store=PostgresDecisionStore(pool),
            callbacks=callbacks,
        )
    except BaseException:
        close()
        raise
    return LiveServices(
        workflow=workflow, topic_lookup=make_topic_lookup(pool.connection), close=close
    )
