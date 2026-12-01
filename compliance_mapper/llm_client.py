"""The only place that talks to an LLM provider (via LangChain). Everything else is pure.

Settings for scored runs (docs/EVAL-RULES.md section 6):
- one provider and one model per reported number; no fallback;
- temperature 0;
- the client's own retries are OFF: every call is exactly one request, so the number of
  requests a run makes is exactly the number shown in the dry run (see GEMINI_MAX_RETRIES
  for why "off" is spelled 1 for Gemini and 0 for Groq);
- the API key is passed explicitly (read from this repo's .env by env_file.read_key), so
  a key exported in the shell for another project is never used;
- the Gemini backend is set to the Developer API (vertexai=False), and a real run
  refuses to start while a shell variable that could change the endpoint or send the
  prompts to LangSmith is set (blocked_env_vars_set). The refusal is the real guard:
  vertexai=False alone is not enough (see make_chat_model).
"""

import json
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import SecretStr

from compliance_mapper.verifier import K, Verification

# Pinned model ids. Gemini: listed as "Stable" and free of charge on the free tier on
# Google's models and pricing pages (checked 2026-12-01). It replaced gemini-3.8-flash in
# the fifth amendment (owner, 2026-12-01): 3.8-flash gave 2 answers in 22 requests on the
# free tier (docs/ABLATION.md, step 4). Groq: listed under production models (checked
# 2026-11-30); not used in scored runs.
MODELS = {"gemini": "gemini-3.6-flash", "groq": "openai/gpt-oss-120b"}
KEY_NAMES = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}
# Seconds one request may take. google-genai also sends it to the server as the request's
# deadline (the X-Server-Timeout header), and the server answers "504 DEADLINE_EXCEEDED"
# when the model is not done by then. Raised from 120 s in the fifth amendment
# (operational): all five 504s on gemini-3.8-flash came about 120 s after the request.
TIMEOUT_SECONDS = 300.0
TEMPERATURE = 0.0  # sent to every model that accepts one (see FIXED_SAMPLING_MODELS)
# Models that take no temperature. langchain-google-genai 4.5.3 lists gemini-3.6-flash
# among the models that "use fixed sampling defaults and ignore custom sampling
# parameters", and removes temperature, top_k and top_p from requests to them (with a
# warning). So no temperature is passed or sent for them, and the cache records say so
# (fifth amendment, 2026-12-01). gemini-3.8-flash and Groq still get TEMPERATURE.
FIXED_SAMPLING_MODELS = frozenset({"gemini-3.6-flash"})
# "No retries" is spelled differently per client. langchain-google-genai documents that
# max_retries=0 means "use the Google SDK default (5 retries)" and max_retries=1 means
# "only the initial request": it becomes google-genai's HttpRetryOptions(attempts=N),
# where attempts counts the first request. The Groq SDK counts retries AFTER the first
# request, so 0 is right there. Checked on langchain-google-genai 4.5.3 + google-genai
# 3.6.1 and langchain-groq 1.2.1 (all pinned in pyproject.toml).
GEMINI_MAX_RETRIES = 1
GROQ_MAX_RETRIES = 0

# Shell variables that would silently change where a prompt goes or who else sees it.
# Read by google-genai / langchain-google-genai: the backend (Vertex AI or Enterprise
# instead of the free Developer API), its project and region, the base URL and API
# version. Read by LangChain / LangSmith: the LangSmith gateway (a proxy for the request)
# and tracing (a copy of every prompt and answer sent to LangSmith). langsmith 0.16.3
# turns tracing on from {LANGSMITH, LANGCHAIN}_{TRACING_V2, TRACING}, so all four are
# listed. A real run stops while any of them is set (scripts.verify_candidates).
BLOCKED_ENV_VARS = (
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_GENAI_USE_ENTERPRISE",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "GOOGLE_GEMINI_BASE_URL",
    "GOOGLE_GENAI_API_VERSION",
    "LANGSMITH_GATEWAY",
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGCHAIN_TRACING_V2",
)

LlmCall = Callable[[str], dict[str, Any]]


def blocked_env_vars_set(environ: Mapping[str, str]) -> list[str]:
    """The names in BLOCKED_ENV_VARS that are set to a non-empty value in environ.

    Pure (the caller passes os.environ), so it is tested with a plain dict. Only names are
    returned, never values: a value could be a project id or a URL the owner keeps private.
    """
    return [name for name in BLOCKED_ENV_VARS if environ.get(name, "")]


def sent_temperature(model: str) -> float | None:
    """The temperature sent to model: None (none sent) for a fixed-sampling model, else 0."""
    return None if model in FIXED_SAMPLING_MODELS else TEMPERATURE


def settings_for(model: str) -> dict[str, Any]:
    """The settings that can change an answer, as they are actually sent to model.

    Part of every cache key (llm_cache.cache_key) and stored in every cache record, so
    changing one forces new calls. Retries and the timeout do not change an answer, so
    they are not in here. "temperature": None means no temperature was sent.
    """
    return {"temperature": sent_temperature(model), "k": K}


def make_chat_model(provider: str, model: str, api_key: str) -> Any:
    """Build the LangChain chat model with an explicit key, its temperature and no retries.

    The temperature is sent_temperature(model): 0, or none at all for a fixed-sampling
    model (FIXED_SAMPLING_MODELS), which LangChain then leaves unset for Gemini 3 models.

    Gemini also gets vertexai=False, so LangChain's own backend choice ignores
    GOOGLE_GENAI_USE_VERTEXAI. That is NOT enough on its own: LangChain builds the
    google-genai Client without passing vertexai, and that Client reads
    GOOGLE_GENAI_USE_VERTEXAI / GOOGLE_GENAI_USE_ENTERPRISE itself and then sends to Vertex
    AI (checked on langchain-google-genai 4.5.3 + google-genai 3.6.1). So a real run
    refuses while those are set (blocked_env_vars_set). Building it makes no network call.
    """
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        options: dict[str, Any] = {
            "model": model,
            "google_api_key": SecretStr(api_key),
            "vertexai": False,
            "max_retries": GEMINI_MAX_RETRIES,
            "timeout": TIMEOUT_SECONDS,
        }
        temperature = sent_temperature(model)
        if temperature is not None:
            options["temperature"] = temperature
        return ChatGoogleGenerativeAI(**options)
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model,
            api_key=SecretStr(api_key),
            temperature=TEMPERATURE,
            max_retries=GROQ_MAX_RETRIES,
            timeout=TIMEOUT_SECONDS,
        )
    raise ValueError(f"unknown provider {provider!r}")


def json_safe(value: Any) -> Any:
    """A copy of value that json.dumps accepts; anything it cannot encode becomes str().

    The provider's response metadata holds SDK objects (enums, nested dicts); the cache
    stores JSON, so they are turned into plain values first.
    """
    return json.loads(json.dumps(value, default=str))


def make_llm_call(provider: str, model: str, api_key: str) -> LlmCall:
    """A function prompt -> response record, using structured output (Verification).

    The record keeps the parsed answer (or the parsing error), the raw text, the token
    usage and the provider's response metadata (finish reason, safety ratings, prompt
    feedback), so it can be cached and a malformed answer diagnosed later. API errors
    (rate limit, network) are NOT caught here: the run script stops on them, keeping what
    is cached.
    """
    structured = make_chat_model(provider, model, api_key).with_structured_output(
        Verification, include_raw=True
    )

    def call(prompt: str) -> dict[str, Any]:
        """Send one prompt; return what came back."""
        out = structured.invoke(prompt)
        raw = out["raw"]
        parsed = out["parsed"]
        error = out["parsing_error"]
        return {
            "parsed": parsed.model_dump() if parsed is not None else None,
            "parsing_error": str(error) if error is not None else None,
            "raw_text": str(raw.text),
            "usage": dict(raw.usage_metadata) if raw.usage_metadata else None,
            "response_metadata": json_safe(dict(raw.response_metadata or {})),
        }

    return call
