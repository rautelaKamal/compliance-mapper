"""The only place that talks to an LLM provider (via LangChain). Everything else is pure.

Settings for scored runs (docs/EVAL-RULES.md section 6):
- one provider and one model per reported number; no fallback (since the sixth
  amendment of step 4, 2026-12-02: Groq openai/gpt-oss-120b);
- temperature 0 where the model takes one (see sent_temperature for what is sent);
- Groq: answers capped at GROQ_MAX_TOKENS, structured output in strict JSON-schema mode;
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

from pydantic import BaseModel, SecretStr

from compliance_mapper.verifier import K, Verification

# Pinned model ids. Gemini: listed as "Stable" and free of charge on the free tier on
# Google's models and pricing pages (checked 2026-12-01). It replaced gemini-3.8-flash in
# the fifth amendment (owner, 2026-12-01): 3.8-flash gave 2 answers in 22 requests on the
# free tier (docs/ABLATION.md, step 4). Groq: openai/gpt-oss-120b, not deprecated on
# Groq's deprecations page (checked 2026-12-02); the scored model since the sixth
# amendment (owner, 2026-12-02), after both Gemini models failed on the free tier.
MODELS = {"gemini": "gemini-3.6-flash", "groq": "openai/gpt-oss-120b"}
KEY_NAMES = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}
# Seconds one request may take. google-genai also sends it to the server as the request's
# deadline (the X-Server-Timeout header), and the server answers "504 DEADLINE_EXCEEDED"
# when the model is not done by then. Raised from 120 s in the fifth amendment
# (operational): all five 504s on gemini-3.8-flash came about 120 s after the request.
TIMEOUT_SECONDS = 300.0
TEMPERATURE = 0.0  # what the code asks for; SENT_TEMPERATURE says what is really sent
# Where the temperature actually sent differs from TEMPERATURE (0); every other model is
# sent 0. gemini-3.6-flash: none. langchain-google-genai 4.5.3 lists it among the models
# that "use fixed sampling defaults and ignore custom sampling parameters" and removes
# temperature, top_k and top_p from requests to them, so none is passed (fifth amendment,
# 2026-12-01). openai/gpt-oss-120b: 1e-8. langchain-groq 1.2.1 replaces a temperature of
# 0 by 1e-8 when it builds the client (sixth amendment, 2026-12-02).
SENT_TEMPERATURE: dict[str, float | None] = {
    "gemini-3.6-flash": None,
    "openai/gpt-oss-120b": 1e-8,
}
# Groq answers are capped (owner, sixth amendment): one runaway answer cannot use up the
# minute's token budget (8K tokens per minute on the free tier). Groq's own default is
# 1024 completion tokens, which its reasoning docs say "may be too low for complex
# reasoning". A truncated answer (finish reason "length") counts as malformed.
GROQ_MAX_TOKENS = 4000
# Settings sent to one model only, beyond temperature and K. Each can change an answer,
# so each is in the cache key. reasoning_effort None: not sent, Groq's default applies
# (its docs list low/medium/high for GPT-OSS but do not state the default).
MODEL_SETTINGS: dict[str, dict[str, Any]] = {
    "openai/gpt-oss-120b": {
        "max_tokens": GROQ_MAX_TOKENS,
        "reasoning_effort": None,
        "structured_output": "json_schema, strict",
    },
}
# Finish reasons that mean the answer was cut off by the output cap (Groq / Gemini).
TRUNCATED_FINISH_REASONS = frozenset({"length", "MAX_TOKENS"})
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
# listed. Read by the groq SDK 1.7.0 (GROQ_BASE_URL, GROQ_CUSTOM_HEADERS) and by
# langchain-groq 1.2.1 (GROQ_API_BASE, GROQ_PROXY): another endpoint, extra headers or a
# proxy for every request (added with the sixth amendment). A real run stops while any
# of them is set (scripts.verify_candidates).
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
    "GROQ_BASE_URL",
    "GROQ_CUSTOM_HEADERS",
    "GROQ_API_BASE",
    "GROQ_PROXY",
)

LlmCall = Callable[[str], dict[str, Any]]


def blocked_env_vars_set(environ: Mapping[str, str]) -> list[str]:
    """The names in BLOCKED_ENV_VARS that are set to a non-empty value in environ.

    Pure (the caller passes os.environ), so it is tested with a plain dict. Only names are
    returned, never values: a value could be a project id or a URL the owner keeps private.
    """
    return [name for name in BLOCKED_ENV_VARS if environ.get(name, "")]


def sent_temperature(model: str) -> float | None:
    """The temperature actually sent to model: SENT_TEMPERATURE, else TEMPERATURE (0).

    None means no temperature is sent at all.
    """
    return SENT_TEMPERATURE.get(model, TEMPERATURE)


def settings_for(model: str) -> dict[str, Any]:
    """The settings that can change an answer, as they are actually sent to model.

    Part of every cache key (llm_cache.cache_key) and stored in every cache record, so
    changing one forces new calls. Retries and the timeout do not change an answer, so
    they are not in here. "temperature": None means no temperature was sent. Models in
    MODEL_SETTINGS add their own (Groq: the output cap, reasoning effort, strict schema).
    """
    return {"temperature": sent_temperature(model), "k": K, **MODEL_SETTINGS.get(model, {})}


def make_chat_model(provider: str, model: str, api_key: str) -> Any:
    """Build the LangChain chat model with an explicit key, its temperature and no retries.

    Gemini: TEMPERATURE, or none at all where sent_temperature(model) is None (LangChain
    then leaves it unset for Gemini 3 models). Groq: TEMPERATURE (LangChain sends 1e-8),
    the GROQ_MAX_TOKENS cap and no reasoning_effort (Groq's default).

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
            max_tokens=GROQ_MAX_TOKENS,
        )
    raise ValueError(f"unknown provider {provider!r}")


def json_safe(value: Any) -> Any:
    """A copy of value that json.dumps accepts; anything it cannot encode becomes str().

    The provider's response metadata holds SDK objects (enums, nested dicts); the cache
    stores JSON, so they are turned into plain values first.
    """
    return json.loads(json.dumps(value, default=str))


def truncation_error(response_metadata: Mapping[str, Any]) -> str | None:
    """Why an answer is unusable because the output cap cut it off, or None if it was not.

    A cut-off answer counts as malformed (owner, sixth amendment), even if what came back
    happens to parse.
    """
    reason = response_metadata.get("finish_reason")
    if reason in TRUNCATED_FINISH_REASONS:
        return f"truncated: finish reason {reason!r} (output cap reached)"
    return None


def structured_output_options(provider: str) -> dict[str, Any]:
    """How each provider is asked for structured output (with the raw reply kept).

    Groq: JSON-schema mode with strict=True: Groq uses constrained decoding, so the reply
    always matches the schema (supported for openai/gpt-oss-120b; langchain-groq 1.2.1
    adds additionalProperties false). Gemini: LangChain's default for the model.
    """
    if provider == "groq":
        return {"method": "json_schema", "strict": True, "include_raw": True}
    return {"include_raw": True}


def make_llm_call(
    provider: str, model: str, api_key: str, schema: type[BaseModel] = Verification
) -> LlmCall:
    """A function prompt -> response record, using structured output (schema).

    schema is the answer format: Verification (prompt v3, step 4) by default, or
    VerificationAbstain (prompt v4, step 5).

    The record keeps the parsed answer (or the parsing error), the raw text, the token
    usage and the provider's response metadata (finish reason, safety ratings, prompt
    feedback), so it can be cached and a malformed answer diagnosed later. API errors
    (rate limit, network) are NOT caught here: the run script stops on them, keeping what
    is cached.
    """
    structured = make_chat_model(provider, model, api_key).with_structured_output(
        schema, **structured_output_options(provider)
    )

    def call(prompt: str) -> dict[str, Any]:
        """Send one prompt; return what came back."""
        out = structured.invoke(prompt)
        raw = out["raw"]
        parsed = out["parsed"]
        error = out["parsing_error"]
        metadata = json_safe(dict(raw.response_metadata or {}))
        truncated = truncation_error(metadata)
        if truncated is not None:
            parsed, error = None, truncated
        return {
            "parsed": parsed.model_dump() if parsed is not None else None,
            "parsing_error": str(error) if error is not None else None,
            "raw_text": str(raw.text),
            "usage": dict(raw.usage_metadata) if raw.usage_metadata else None,
            "response_metadata": metadata,
        }

    return call
