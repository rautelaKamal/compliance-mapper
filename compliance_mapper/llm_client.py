"""The only place that talks to an LLM provider (via LangChain). Everything else is pure.

Settings for scored runs (docs/EVAL-RULES.md section 6):
- one provider and one model per reported number; no fallback;
- temperature 0;
- the client's own retries are OFF (max_retries=0): every request is one call, so the
  number of calls a run makes is exactly the number shown in the dry run;
- the API key is passed explicitly (read from this repo's .env by env_file.read_key), so
  a key exported in the shell for another project is never used.
"""

from collections.abc import Callable
from typing import Any

from pydantic import SecretStr

from compliance_mapper.verifier import K, Verification

# Pinned model ids. Gemini: listed as "Stable" and free of charge on the free tier on
# Google's models and pricing pages (checked 2026-11-30). Groq: listed under production
# models (checked 2026-11-30); not used in scored runs.
MODELS = {"gemini": "gemini-3.8-flash", "groq": "openai/gpt-oss-120b"}
KEY_NAMES = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}
TIMEOUT_SECONDS = 120.0
TEMPERATURE = 0.0
# The settings that can change an answer, defined once. They are part of every cache key
# (llm_cache.cache_key), so changing one forces new calls. Retries and the timeout do
# not change an answer, so they are not in here.
SETTINGS: dict[str, Any] = {"temperature": TEMPERATURE, "k": K}

LlmCall = Callable[[str], dict[str, Any]]


def make_chat_model(provider: str, model: str, api_key: str) -> Any:
    """Build the LangChain chat model with an explicit key, TEMPERATURE (0) and no retries.

    Building it makes no network call.
    """
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=SecretStr(api_key),
            temperature=TEMPERATURE,
            max_retries=0,
            timeout=TIMEOUT_SECONDS,
        )
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model,
            api_key=SecretStr(api_key),
            temperature=TEMPERATURE,
            max_retries=0,
            timeout=TIMEOUT_SECONDS,
        )
    raise ValueError(f"unknown provider {provider!r}")


def make_llm_call(provider: str, model: str, api_key: str) -> LlmCall:
    """A function prompt -> response record, using structured output (Verification).

    The record keeps the parsed answer (or the parsing error), the raw text and the
    token usage, so it can be cached and checked later. API errors (rate limit, network)
    are NOT caught here: the run script stops on them, keeping what is cached.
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
        }

    return call
