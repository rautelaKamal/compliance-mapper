"""Wire the real live service together: database, embedder, LLM calls, tracing, workflow.

The HTTP API (compliance_mapper/api.py) and the MCP server (compliance_mapper/mcp_server.py)
call build_live_services() in their main() functions. It needs Postgres with the three
migrations applied, the live index built with the active embedding model, that model on
disk, and a Groq key in the repo's .env. A test passes a fake embedder and fake LLM calls
instead (tests/test_live_wiring.py), so the whole path runs without a model or a network.

The embedding model is chosen by LIVE_EMBEDDING in .env (owner, 2026-12-09), and the
start-up log says which one is active:
- "finetuned" (the default, also when missing or empty): step 6b's fine-tuned bge-m3 of
  seed 1, the adopted configuration. Its weights are private: fetched once with the
  owner's Hugging Face read token into data/models/step6-seed1/
  (compliance_mapper/live_model.py);
- "base": the public BAAI/bge-m3, so a plain clone without that token can run the
  service. With the same retriever and prompt v4 it is step 5's configuration (scored on
  DEV, never on TEST). Its live index is built with `scripts.embed_topics --live`, which
  also puts the model in the local Hugging Face cache; the service then loads it from
  that cache only (local_files_only), never from the Hub.

What it builds, in order:
1. refuses to start while a shell variable could redirect the prompts or switch on
   LangSmith's global tracing (the same guard as the scored runs; live tracing is opt-in
   through .env only, compliance_mapper/tracing.py);
2. two connection pools: one for our own SQL (tuple rows), one for LangGraph's
   checkpointer (it needs dict rows and prepare_threshold=0), and checks the database is
   ready (migrations applied, live index present);
3. the LLMs: Groq openai/gpt-oss-120b (the scored model) only, unless .env says
   LIVE_GEMINI_FALLBACK=on: then gemini-3.6-flash follows as the live-only fallback (read
   before anything slow, so a missing key fails at once). The start-up line names the
   active providers;
4. the workflow with retrieve (step 1b's retriever over the live index, embedded with
   the active model), verify (step 5's prompt v4, which also asks whether none of the
   candidates fits), the auto-accept threshold from config (None: every mapping is
   reviewed), the topic check, the Postgres checkpointer, the decision store, the model
   name and prompt version written into every proposal, and the tracing callbacks. With
   the fine-tuned model this is the adopted step 6b (owner, 2026-12-09).
The model's files are checked at start (fine-tuned: live_model.require_live_model, the
pinned SHA-256 and every file against its training manifest; base: present in the local
Hugging Face cache) but the model is loaded only on the first mapping, so a process used
only for reviews never loads it (one model at a time on the 8 GB laptop). The live
service never downloads a model.
Status lines go to stderr: the MCP server's stdout carries its protocol messages.
"""

import os
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from compliance_mapper import config, env_file, live_model
from compliance_mapper.db import Connection, applied_migrations
from compliance_mapper.decisions import PostgresDecisionStore
from compliance_mapper.embedding import EMBED_DIM, BgeM3Embedder, Embedder
from compliance_mapper.live import (
    LIVE_PROMPT_VERSION,
    NamedLlm,
    live_index_command,
    make_retrieve,
    make_texts,
    make_topic_exists,
    make_topic_lookup,
    make_verify,
    require_live_index,
)
from compliance_mapper.live_models import MappingWorkflow, TopicLookup
from compliance_mapper.llm_client import KEY_NAMES, MODELS, blocked_env_vars_set, make_llm_call
from compliance_mapper.tracing import live_callbacks, read_env_values
from compliance_mapper.verifier import SCHEMAS
from compliance_mapper.workflow import LangGraphWorkflow

REQUIRED_MIGRATIONS = ("001_core.sql", "002_mappings.sql", "003_mapping_provenance.sql")
POOL_MAX_SIZE = 4  # a few concurrent requests; the 8 GB laptop is the real limit

# The Gemini fallback's switch, read from the repo's .env only (owner, 2026-12-03: live
# sessions use Groq only; the fallback is for the owner's local testing). Off unless it
# is "on"; a GEMINI_API_KEY alone does not switch it on.
GEMINI_FALLBACK_NAME = "LIVE_GEMINI_FALLBACK"
SWITCH_VALUES = {"on": True, "off": False, "": False}

# The embedding model switch (owner, 2026-12-09), read from the repo's .env only, like the
# other live switches. Missing or empty means "finetuned": step 6b stays the default.
EMBEDDING_SWITCH_NAME = "LIVE_EMBEDDING"
EMBEDDING_CHOICES = {"finetuned": "finetuned", "": "finetuned", "base": "base"}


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


def gemini_fallback_on(values: Mapping[str, str]) -> bool:
    """True only if the .env values say LIVE_GEMINI_FALLBACK=on.

    Missing, empty or "off" means off. Any other value raises, so a typo like "yes" is
    noticed instead of silently meaning off (the same rule as LIVE_TRACING in tracing.py).
    Pure, so it is tested with a plain dict.
    """
    value = values.get(GEMINI_FALLBACK_NAME, "")
    if value not in SWITCH_VALUES:
        raise ValueError(f"{GEMINI_FALLBACK_NAME} in .env must be 'on' or 'off', got {value!r}")
    return SWITCH_VALUES[value]


def live_llms(env_path: Path = env_file.ENV_FILE) -> list[NamedLlm]:
    """Groq (the scored model), then Gemini only if .env says LIVE_GEMINI_FALLBACK=on.

    Keys and the switch come only from the repo's .env. The Groq key is required. A
    GEMINI_API_KEY alone does not switch the fallback on. With the switch on, the Gemini
    key is required too: the fallback was asked for, so a missing key stops the start
    instead of quietly running without it.
    """
    llms = [_named("groq", env_file.read_key(KEY_NAMES["groq"], env_path))]
    values = env_file.parse_env_text(env_path.read_text(encoding="utf-8"))
    if not gemini_fallback_on(values):
        say(f"Gemini fallback: off ({GEMINI_FALLBACK_NAME} is not 'on' in .env)")
        return llms
    gemini_key = values.get(KEY_NAMES["gemini"], "")
    if not gemini_key:
        raise SystemExit(
            f"{GEMINI_FALLBACK_NAME}=on but {KEY_NAMES['gemini']} is missing or empty in .env"
        )
    say(f"Gemini fallback: on ({GEMINI_FALLBACK_NAME}=on in .env)")
    llms.append(_named("gemini", gemini_key))
    return llms


def llm_status_line(llm_names: Sequence[str], tracing: bool) -> str:
    """The start-up line naming the active LLM providers and their models, in the order tried.

    A name is "<provider>/<model>"; the provider is the part before the first "/".
    """
    providers = ", ".join(name.split("/", 1)[0] for name in llm_names)
    models = list(llm_names)
    return f"LLM providers active: {providers}; models in order: {models}; tracing: {tracing}"


def _named(provider: str, api_key: str) -> NamedLlm:
    """("<provider>/<model>", the call) for one provider's pinned model.

    The call answers in the live prompt's schema (prompt v4: judgements and none_fit).
    """
    model = MODELS[provider]
    schema = SCHEMAS[LIVE_PROMPT_VERSION]
    return f"{provider}/{model}", make_llm_call(provider, model, api_key, schema)


class LazyEmbedder:
    """An Embedder that loads its model on the first embed() call, not when built.

    The HTTP API and the MCP server each build the live services. A process that only
    serves reviews never embeds, so it never loads the model. The lock makes two first
    requests load it once.
    """

    def __init__(self, load: Callable[[], Embedder], dim: int = EMBED_DIM) -> None:
        """Remember how to load the model; load nothing yet.

        dim is known before loading: the index column is vector(EMBED_DIM).
        """
        self._load = load
        self._model: Embedder | None = None
        self._lock = threading.Lock()
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        """Load the model if this is the first call, then embed the texts."""
        with self._lock:
            if self._model is None:
                say("loading the embedding model (first mapping) ...")
                model = self._load()
                if model.dim != self.dim:
                    raise ValueError(f"model gives {model.dim}-dim vectors, index has {self.dim}")
                self._model = model
        return self._model.embed(texts)


def fine_tuned_embedder() -> Embedder:
    """Step 6b's fine-tuned bge-m3 (seed 1): its weights checked now, the model loaded later.

    require_live_model stops the start, with the fetch command, unless the local folder
    holds exactly the pinned weights and manifest (compliance_mapper/live_model.py).
    Reading every file once to hash it takes about a second on the laptop's disk; loading
    the model waits for the first mapping.
    """
    folder = live_model.require_live_model()
    say(f"fine-tuned embedding model checked: {folder} (pinned SHA-256 and manifest match)")
    return LazyEmbedder(lambda: live_model.load_live_embedder(folder, config.embed_batch_size()))


def embedding_choice(values: Mapping[str, str]) -> str:
    """'finetuned' or 'base', from the .env values; missing or empty means 'finetuned'.

    Any other value raises, so a typo like "fine-tuned" is noticed instead of silently
    picking a model (the same rule as LIVE_GEMINI_FALLBACK). Pure, so it is tested with a
    plain dict.
    """
    value = values.get(EMBEDDING_SWITCH_NAME, "")
    if value not in EMBEDDING_CHOICES:
        raise ValueError(
            f"{EMBEDDING_SWITCH_NAME} in .env must be 'finetuned' or 'base', got {value!r}"
        )
    return EMBEDDING_CHOICES[value]


def model_in_hf_cache(model_name: str) -> bool:
    """True if the model's modules.json is in the local Hugging Face cache (no network call).

    Building the base live index (scripts.embed_topics --live) downloads the whole model
    into that cache, so the file is there at least whenever that step ran on this machine
    (any other earlier load of the model puts it there too).
    """
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(model_name, "modules.json"), str)


def base_embedder(model_name: str) -> Embedder:
    """The public base model: checked in the local cache now, loaded on the first mapping.

    It is loaded by its Hub id, as the base live index was built (scripts.embed_topics
    --live), but from the local cache only (local_files_only=True): the live service never
    contacts the Hub, so a newer revision pushed there can never change the queries'
    vectors behind the index's back, and an incomplete cache fails instead of
    downloading. No Hugging Face token is needed. The Docker image has no Hugging Face
    cache, so this check stops a base start there, with what to do instead.
    """
    if model_name != config.DEFAULT_EMBED_MODEL:
        raise SystemExit(
            f"{EMBEDDING_SWITCH_NAME}=base runs {config.DEFAULT_EMBED_MODEL}, but EMBED_MODEL "
            f"in the shell says {model_name!r}: unset it (scripts.embed_topics --live stores "
            "the base live index under that name too)"
        )
    if not model_in_hf_cache(model_name):
        raise SystemExit(
            f"live embedding model not usable: {model_name} is not in the local Hugging Face "
            f"cache. To fix: build its live index first ({live_index_command(model_name)}), "
            "which downloads the public model (no token). In Docker, use "
            f"{EMBEDDING_SWITCH_NAME}=finetuned: the image never downloads a model "
            "(docs/DOCKER.md)"
        )
    say(f"base embedding model checked: {model_name} is in the local Hugging Face cache")
    return LazyEmbedder(
        lambda: BgeM3Embedder(
            model_name=model_name, batch_size=config.embed_batch_size(), local_files_only=True
        )
    )


def embedding_status_line(choice: str, model_name: str) -> str:
    """The start-up line that says which embedding model is active, and what that means."""
    if choice == "base":
        meaning = (
            "the public base model; with prompt v4 this is step 5's configuration (scored on "
            "DEV only), not the adopted step 6b"
        )
    else:
        meaning = "step 6b's fine-tuned bge-m3 (seed 1), the adopted configuration"
    return f"embedding: {EMBEDDING_SWITCH_NAME}={choice} -> {model_name}, {meaning}"


def live_embedding(env_path: Path = env_file.ENV_FILE) -> tuple[Embedder, str]:
    """The embedder and the name its live index rows are stored under, as .env says.

    LIVE_EMBEDDING=finetuned (or missing): step 6b's seed 1, rows under
    live_model.LIVE_MODEL_NAME. LIVE_EMBEDDING=base: BAAI/bge-m3, read through
    config.embed_model_name(), the same name scripts.embed_topics --live stores the base
    rows under (base_embedder refuses if EMBED_MODEL names another model). Either model's
    files are checked now; a missing model stops the start before any pool is opened.
    """
    choice = embedding_choice(read_env_values(env_path))
    if choice == "base":
        model_name = config.embed_model_name()
        embedder = base_embedder(model_name)
    else:
        model_name = live_model.LIVE_MODEL_NAME
        embedder = fine_tuned_embedder()
    say(embedding_status_line(choice, model_name))
    return embedder, model_name


def open_pool(url: str, kwargs: dict[str, Any]) -> ConnectionPool[Any]:
    """Open a small connection pool and wait until it has a connection.

    check=ConnectionPool.check_connection makes the pool test a connection (one empty
    query) each time it hands one out, and replace it if the server closed it. Without
    it, a Postgres restart left every pooled connection dead, and the first request on
    each one failed with a 500 (seen live on 2026-12-09; owner exception 2026-12-10 in
    CLAUDE.md). Nothing else changes: same pool sizes, same connections, same queries.
    """
    pool: ConnectionPool[Any] = ConnectionPool(
        url,
        kwargs=kwargs,
        min_size=1,
        max_size=POOL_MAX_SIZE,
        open=False,
        check=ConnectionPool.check_connection,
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

    Defaults: the database from config.database_url(), the embedding model .env's
    LIVE_EMBEDDING chooses (live_embedding: step 6b's fine-tuned seed 1 unless it says
    "base"; its files checked now, loaded by a LazyEmbedder on the first mapping), Groq
    (plus Gemini only if .env says LIVE_GEMINI_FALLBACK=on), and the tracing callbacks
    from .env (an empty list unless LIVE_TRACING=on). Keys, tracing settings and the
    model's files are checked first, so a missing key or model fails before any pool is
    opened. Every proposal records the model name and the prompt version.

    embedder and model_name go together (both or neither): the model's name says which
    index rows are searched, so a name without its embedder (or the reverse) would search
    one model's rows with another model's query vectors, silently.
    """
    if (embedder is None) != (model_name is None):
        raise ValueError("pass embedder and model_name together, or neither")
    refuse_blocked_env()
    llms = list(llms) if llms is not None else live_llms()
    callbacks = callbacks if callbacks is not None else live_callbacks()
    url = url or config.database_url()
    if embedder is None or model_name is None:
        the_embedder, model_name = live_embedding()
    else:
        the_embedder = embedder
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
        say(f"embedding model: {model_name}; verifier prompt: {LIVE_PROMPT_VERSION}")
        say(llm_status_line([name for name, _call in llms], bool(callbacks)))
        say(f"auto-accept threshold: {config.LIVE_AUTO_ACCEPT_THRESHOLD} (None: all reviewed)")
        workflow = LangGraphWorkflow(
            retrieve=make_retrieve(pool.connection, the_embedder, model_name),
            verify=make_verify(make_texts(pool.connection, model_name), llms),
            threshold=config.LIVE_AUTO_ACCEPT_THRESHOLD,
            topic_exists=make_topic_exists(pool.connection),
            checkpointer=checkpointer,
            store=PostgresDecisionStore(pool),
            embedding_model=model_name,
            prompt_version=LIVE_PROMPT_VERSION,
            callbacks=callbacks,
        )
    except BaseException:
        close()
        raise
    return LiveServices(
        workflow=workflow, topic_lookup=make_topic_lookup(pool.connection), close=close
    )
