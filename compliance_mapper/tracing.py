"""LangSmith tracing for the LIVE service only: opt-in, off by default, settings from .env.

live_callbacks() gives the LangChain callbacks that the live workflow passes in the config
of every graph invoke. Normally that list is empty: nothing is traced. Only when the
repo's .env says LIVE_TRACING=on AND has a LANGSMITH_API_KEY does it hold one
LangChainTracer, bound to an explicit langsmith.Client. Every graph run is then sent to
LangSmith: the query, the nodes, and the verifier LLM's prompts and answers (so rule texts
leave this machine). See docs/TRACING.md.

Why explicit callbacks and not the LANGSMITH_TRACING environment variable: that variable
turns tracing on for EVERY LangChain call in the process, and for every later command
started from the same shell, a scored run included (scripts/verify_candidates.py refuses
to start while it is set). So this module never reads os.environ and never sets it, and
the scored-run code never imports it.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tracers import LangChainTracer
from langsmith import Client

from compliance_mapper import env_file

# Names read from the repo's .env (never from the shell). LIVE_TRACING is ours: langsmith
# does not read it, so it switches nothing on even if .env were ever loaded into the shell
# (e.g. `uv run --env-file .env`). A LANGSMITH_API_KEY alone does not switch tracing on.
OPT_IN_NAME = "LIVE_TRACING"
API_KEY_NAME = "LANGSMITH_API_KEY"
PROJECT_NAME = "LANGSMITH_PROJECT"
ENDPOINT_NAME = "LANGSMITH_ENDPOINT"
OPT_IN_VALUES = {"on": True, "off": False, "": False}
DEFAULT_PROJECT = "compliance-mapper-live"
# langsmith 0.16.3's own default API URL (langsmith/utils.py, get_api_url). Passed
# explicitly so a shell LANGSMITH_ENDPOINT / LANGCHAIN_ENDPOINT or a langsmith CLI profile
# cannot change where the traces go. Set ENDPOINT_NAME in .env for another region.
DEFAULT_ENDPOINT = "https://api.smith.langchain.com"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TracingSettings:
    """Everything the tracer needs, all taken from the .env file."""

    api_key: str
    project_name: str
    api_url: str


def read_env_values(env_path: Path) -> dict[str, str]:
    """The KEY=VALUE pairs of the .env file, or {} when there is no such file.

    Uses env_file.parse_env_text, not env_file.read_key: read_key exits when a key is
    missing, and a missing LangSmith key must simply mean "no tracing".
    """
    if not env_path.exists():
        return {}
    return env_file.parse_env_text(env_path.read_text(encoding="utf-8"))


def tracing_settings(values: Mapping[str, str]) -> TracingSettings | None:
    """Decide from the .env values whether to trace; None means "do not trace".

    Tracing needs both LIVE_TRACING=on and a non-empty LANGSMITH_API_KEY. A value of
    LIVE_TRACING other than on/off raises, so a typo like "yes" is noticed instead of
    silently meaning off. Opted in without a key: a warning naming the variable (never a
    value), and no tracing. Pure, so it is tested with a plain dict.
    """
    opt_in = values.get(OPT_IN_NAME, "")
    if opt_in not in OPT_IN_VALUES:
        raise ValueError(f"{OPT_IN_NAME} in .env must be 'on' or 'off', got {opt_in!r}")
    if not OPT_IN_VALUES[opt_in]:
        return None
    api_key = values.get(API_KEY_NAME, "")
    if not api_key:
        logger.warning(
            "%s=on but %s is missing or empty in .env: no tracing", OPT_IN_NAME, API_KEY_NAME
        )
        return None
    return TracingSettings(
        api_key=api_key,
        project_name=values.get(PROJECT_NAME, "") or DEFAULT_PROJECT,
        api_url=values.get(ENDPOINT_NAME, "") or DEFAULT_ENDPOINT,
    )


def make_tracer(settings: TracingSettings) -> LangChainTracer:
    """A LangChainTracer that sends runs to settings.project_name with an explicit Client.

    The key, the URL and the tracing mode are passed explicitly, so the shell's
    LANGSMITH_API_KEY / LANGSMITH_ENDPOINT / LANGSMITH_TRACING_MODE are not used for them
    (langsmith 0.16.3 only falls back to the environment for arguments left as None).
    Building the Client makes no request itself, but it starts langsmith's background
    sender thread, which right away asks the server for its settings (GET /info). Runs are
    queued and sent by that thread, so a slow LangSmith does not slow down a request.
    """
    client = Client(api_url=settings.api_url, api_key=settings.api_key, tracing_mode="langsmith")
    return LangChainTracer(project_name=settings.project_name, client=client)


def live_callbacks(env_path: Path = env_file.ENV_FILE) -> list[BaseCallbackHandler]:
    """The callbacks for every live graph invoke: [] (off) or [one LangSmith tracer] (on).

    Reads only the given .env file. Call it once when the live service starts and reuse
    the list: each call with tracing on builds a new Client with its own sender thread.
    """
    settings = tracing_settings(read_env_values(env_path))
    if settings is None:
        return []
    return [make_tracer(settings)]
