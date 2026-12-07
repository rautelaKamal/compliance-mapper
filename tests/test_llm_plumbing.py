"""Keys, cache and the call loop of the LLM verifier. No network: the call is a fake."""

import argparse
import hashlib
import json
import time
import types
from pathlib import Path
from typing import Any

import pytest

from compliance_mapper import env_file, llm_client, verifier
from compliance_mapper.env_file import parse_env_text, read_key
from compliance_mapper.llm_cache import cache_key, cache_path, read_cached, write_cached
from scripts import verify_candidates
from scripts.cache_candidates import slug_of


def test_parse_env_text_skips_comments_and_strips_quotes() -> None:
    text = "# comment\n\nGEMINI_API_KEY='abc'\nGROQ_API_KEY = \"x=y\"\nEMPTY=\nnot a line\n"
    assert parse_env_text(text) == {"GEMINI_API_KEY": "abc", "GROQ_API_KEY": "x=y", "EMPTY": ""}


def test_read_key_uses_the_file_never_the_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY=repo-key\nGROQ_API_KEY=\n")
    monkeypatch.setenv("GEMINI_API_KEY", "shell-key")
    monkeypatch.setenv("GROQ_API_KEY", "shell-groq")
    assert read_key("GEMINI_API_KEY", env) == "repo-key"
    with pytest.raises(SystemExit, match="GROQ_API_KEY is missing or empty"):
        read_key("GROQ_API_KEY", env)  # empty in the file: the shell value is NOT used
    with pytest.raises(SystemExit, match="not found"):
        read_key("GEMINI_API_KEY", tmp_path / "missing.env")


def test_cache_key_changes_with_every_input() -> None:
    settings = {"temperature": 0.0, "k": 10}
    base = cache_key("gemini", "m", "sha", "prompt", ["a", "b"], settings)
    assert base == cache_key("gemini", "m", "sha", "prompt", ["a", "b"], dict(settings))
    others = [
        cache_key("groq", "m", "sha", "prompt", ["a", "b"], settings),
        cache_key("gemini", "m2", "sha", "prompt", ["a", "b"], settings),
        cache_key("gemini", "m", "sha2", "prompt", ["a", "b"], settings),
        cache_key("gemini", "m", "sha", "prompt!", ["a", "b"], settings),
        cache_key("gemini", "m", "sha", "prompt", ["b", "a"], settings),
        cache_key("gemini", "m", "sha", "prompt", ["a", "b"], {**settings, "temperature": 0.5}),
    ]
    assert base not in others and len(set(others)) == 6


IDS = [f"c{i}" for i in range(12)]  # 12 candidates: the first K=10 are shown
TEXTS = {c: f"Topic {c}\nlinked text of {c}" for c in IDS}
QUERY = "All admin logins need an OTP"


def item_key(
    query: str = QUERY, ids: list[str] = IDS, model: str = "m", texts: dict[str, str] = TEXTS
) -> str:
    """The cache file name (key + .json) the script gives one fake DEV case."""
    row = {"query_text": query, "candidates": [[c, 0.1] for c in ids]}
    item = verify_candidates.make_item("X", row, texts, "gemini", model)
    name: str = item["path"].name
    return name


def test_item_key_is_equal_for_identical_inputs() -> None:
    assert item_key() == item_key()


def test_item_key_changes_with_query_model_and_candidates() -> None:
    swapped = [IDS[1], IDS[0], *IDS[2:]]
    others = [
        item_key(query="All admin logins need a password"),
        item_key(model="m2"),
        item_key(ids=swapped),  # same top 10, another order
        item_key(ids=[*IDS[:9], "c11", "c9", "c10"]),  # another topic shown as J
    ]
    assert item_key() not in others and len(set(others)) == 4
    # candidates 11+ are never shown, so they cannot change the answer or the key
    assert item_key(ids=[*IDS[:10], "c11", "c10"]) == item_key()


def test_item_key_changes_with_order_even_if_the_prompt_is_the_same() -> None:
    same_text = {**TEXTS, "c1": TEXTS["c0"]}  # two topics with identical text
    swapped = [IDS[1], IDS[0], *IDS[2:]]
    # the prompts are identical, but letter A now stands for another topic
    assert item_key(ids=swapped, texts=same_text) != item_key(texts=same_text)


def test_item_key_changes_with_prompt_wording_schema_or_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = item_key()
    monkeypatch.setattr(verifier, "PROMPT_INTRO", verifier.PROMPT_INTRO + " Think first.")
    wording = item_key()
    monkeypatch.undo()
    assert item_key() == base
    # a schema change alone leaves the prompt text unchanged; the key still changes
    monkeypatch.setattr(verifier.Verification, "model_json_schema", lambda: {"x": 1})
    schema = item_key()
    monkeypatch.undo()
    settings = {**llm_client.settings_for("m"), "temperature": 0.5}
    monkeypatch.setattr(verify_candidates, "settings_for", lambda model: settings)
    temperature = item_key()
    assert len({base, wording, schema, temperature}) == 4


def test_item_keeps_the_label_map_and_never_puts_an_id_in_the_prompt() -> None:
    ids = ["704-530", "111-222"]
    row = {"query_text": QUERY, "candidates": [[c, 0.1] for c in ids]}
    texts = {"704-530": "Enforce high entropy", "111-222": "Logging"}
    item = verify_candidates.make_item("X", row, texts, "gemini", "m")
    assert item["labels"] == {"A": "704-530", "B": "111-222"}
    assert "704-530" not in item["prompt"] and "111-222" not in item["prompt"]


def test_cache_round_trip(tmp_path: Path) -> None:
    path = cache_path(tmp_path / "gemini", "abc")
    assert read_cached(path) is None
    write_cached(path, {"parsed": None, "parsing_error": "bad"})
    assert read_cached(path) == {"parsed": None, "parsing_error": "bad"}


@pytest.mark.parametrize(
    ("provider", "module", "field", "max_retries", "temperature"),
    [
        ("gemini", "langchain_google_genai", "google_api_key", 1, None),  # fixed sampling
        ("groq", "langchain_groq", "groq_api_key", 0, 1e-8),  # langchain-groq: 0 -> 1e-8
    ],
)
def test_client_uses_the_explicit_key_even_if_the_shell_has_others(
    provider: str,
    module: str,
    field: str,
    max_retries: int,
    temperature: float | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip(module)
    clear_blocked_env(monkeypatch)
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.setenv(name, f"shell-{name}")
    model = llm_client.make_chat_model(provider, llm_client.MODELS[provider], "repo-key")
    assert getattr(model, field).get_secret_value() == "repo-key"
    assert llm_client.settings_for(llm_client.MODELS[provider])["temperature"] == temperature
    if temperature is None:
        assert model.temperature is None  # none passed, none sent
    else:
        # langchain-groq 1.2.1 replaces temperature 0 by 1e-8 when it builds the client.
        assert model.temperature <= 1e-8
    # "no retries", spelled the way each client means it (see llm_client.GEMINI_MAX_RETRIES)
    assert model.max_retries == max_retries


def test_gemini_sends_exactly_one_request_per_call(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("langchain_google_genai")
    from langchain_core.messages import HumanMessage

    clear_blocked_env(monkeypatch)
    model = llm_client.make_chat_model("gemini", llm_client.MODELS["gemini"], "repo-key")
    # _prepare_request is private API: it builds the request config without sending it.
    # It is safe to rely on because langchain-google-genai (4.5.3) and google-genai (3.6.1)
    # are pinned in pyproject.toml; an upgrade that changes it fails this test.
    request = model._prepare_request([HumanMessage("x")])
    assert request["config"].http_options.retry_options.attempts == 1  # no retry


def test_gemini_request_deadline_is_the_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    # Fifth amendment (operational): 300 s, in milliseconds in google-genai's HttpOptions;
    # google-genai also sends it to the server as the request's deadline.
    pytest.importorskip("langchain_google_genai")
    from langchain_core.messages import HumanMessage

    clear_blocked_env(monkeypatch)
    model = llm_client.make_chat_model("gemini", llm_client.MODELS["gemini"], "repo-key")
    request = model._prepare_request([HumanMessage("x")])
    assert llm_client.TIMEOUT_SECONDS == 300.0
    assert request["config"].http_options.timeout == 300_000


@pytest.mark.parametrize(
    ("model_id", "sent"), [("gemini-3.6-flash", None), ("gemini-3.8-flash", 0.0)]
)
def test_gemini_temperature_is_sent_only_where_the_model_takes_one(
    model_id: str, sent: float | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # gemini-3.6-flash uses fixed sampling (fifth amendment): no temperature in the request
    # and no "will be ignored" warning; gemini-3.8-flash still gets temperature 0.
    pytest.importorskip("langchain_google_genai")
    import warnings

    from langchain_core.messages import HumanMessage

    clear_blocked_env(monkeypatch)
    model = llm_client.make_chat_model("gemini", model_id, "repo-key")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a dropped-parameter warning would fail the test
        request = model._prepare_request([HumanMessage("x")])
    assert request["config"].temperature == sent
    assert llm_client.settings_for(model_id) == {"temperature": sent, "k": 10}


def test_groq_sends_exactly_one_request_per_call() -> None:
    pytest.importorskip("langchain_groq")
    model = llm_client.make_chat_model("groq", llm_client.MODELS["groq"], "repo-key")
    # private API: the groq SDK client inside ChatGroq (versions locked in uv.lock). Its
    # max_retries counts retries AFTER the first request, so 0 means one request.
    assert model.client._client.max_retries == 0


def test_gemini_backend_stays_the_developer_api_and_key_stays_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("langchain_google_genai")
    clear_blocked_env(monkeypatch)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    model = llm_client.make_chat_model("gemini", llm_client.MODELS["gemini"], "repo-key")
    assert model._use_vertexai is False  # LangChain's choice: vertexai=False wins
    assert model.google_api_key.get_secret_value() == "repo-key"
    # ...but the google-genai Client inside still reads the variable and points at Vertex
    # AI (langchain-google-genai 4.5.3, google-genai 3.6.1). This is why a real run
    # refuses while it is set (test_make_calls_refuses_while_a_blocked_variable_is_set).
    assert model.client._api_client.vertexai is True


def test_blocked_env_vars_set_lists_only_non_empty_names() -> None:
    assert llm_client.blocked_env_vars_set({}) == []
    assert llm_client.blocked_env_vars_set({"GOOGLE_CLOUD_PROJECT": ""}) == []  # empty
    assert llm_client.blocked_env_vars_set({"HOME": "/x", "GEMINI_API_KEY": "k"}) == []
    environ = {"LANGCHAIN_TRACING_V2": "true", "GOOGLE_GENAI_USE_VERTEXAI": "1"}
    assert llm_client.blocked_env_vars_set(environ) == [  # in BLOCKED_ENV_VARS order
        "GOOGLE_GENAI_USE_VERTEXAI",
        "LANGCHAIN_TRACING_V2",
    ]


def test_brief_variables_are_all_blocked() -> None:
    required = {
        "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_GENAI_USE_ENTERPRISE",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "GOOGLE_GEMINI_BASE_URL",
        "GOOGLE_GENAI_API_VERSION",
        "LANGSMITH_GATEWAY",
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
    }
    assert required <= set(llm_client.BLOCKED_ENV_VARS)


class FakeRaw:
    """The parts of a LangChain AIMessage that make_llm_call reads."""

    text = '{"judgements": []}'
    usage_metadata = {"input_tokens": 7, "output_tokens": 3}
    # an SDK object json cannot encode, as the real metadata holds (e.g. safety ratings)
    response_metadata = {"finish_reason": "STOP", "prompt_feedback": object()}


class FakeStructured:
    """Stands in for chat_model.with_structured_output(...): no network."""

    def invoke(self, prompt: str) -> dict[str, Any]:
        """Answer every prompt with an empty, well-typed Verification."""
        return {
            "raw": FakeRaw(),
            "parsed": verifier.Verification(judgements=[]),
            "parsing_error": None,
        }


class FakeChatModel:
    """Stands in for the LangChain chat model; keeps the structured-output options asked for."""

    def __init__(self, structured: Any = None) -> None:
        self.options: dict[str, Any] | None = None
        self.structured = structured or FakeStructured()

    def with_structured_output(self, schema: Any, **options: Any) -> Any:
        """Remember the options; return the fake structured runnable."""
        self.options = options
        return self.structured


def test_call_record_keeps_json_safe_response_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_client, "make_chat_model", lambda p, m, k: FakeChatModel())
    record = llm_client.make_llm_call("gemini", "m", "k")("prompt")
    assert record["response_metadata"]["finish_reason"] == "STOP"
    assert isinstance(record["response_metadata"]["prompt_feedback"], str)
    assert record["usage"] == {"input_tokens": 7, "output_tokens": 3}
    assert json.loads(json.dumps(record)) == record  # the cache can store it as it is


def items_for(tmp_path: Path, n: int) -> list[dict[str, Any]]:
    """n fake work items, each with its own cache file in tmp_path."""
    return [
        {
            "prompt": f"p{i}",
            "path": tmp_path / f"{i}.json",
            "row": {"case_id": f"X:{i}"},
            "labels": {"A": f"id-{i}"},
        }
        for i in range(n)
    ]


class FakeServerError(Exception):
    """Like Gemini's server errors: an int `.code` and "503 UNAVAILABLE ..." text."""

    def __init__(self, code: int, status: str) -> None:
        super().__init__(f"{code} {status}. try later (key secret-123)")
        self.code = code


def client_error(code: int, status: str) -> Exception:
    """Like LangChain's 4xx errors: no `.code` of its own; the original is the __cause__."""
    error = RuntimeError(f"Error calling model 'm' ({status}): {code} {status} secret-123")
    error.__cause__ = FakeServerError(code, status)
    return error


def run_make_calls(
    monkeypatch: pytest.MonkeyPatch,
    items: list[dict[str, Any]],
    max_calls: int,
    errors: dict[int, Exception] | None = None,
    model: str = "m",
    usage: dict[str, Any] | None = None,
) -> tuple[list[str], list[float]]:
    """Run make_calls with a fake key and a fake call; return the prompts sent and the waits.

    errors maps a request number (1 = the first request) to the error that request raises;
    every other request gets an answer. time.sleep is replaced, so no test waits.
    """
    sent: list[str] = []
    waits: list[float] = []
    scripted = errors or {}

    def fake_call(prompt: str) -> dict[str, Any]:
        sent.append(prompt)
        if len(sent) in scripted:
            raise scripted[len(sent)]
        return {"parsed": {"judgements": []}, "parsing_error": None, "raw_text": "", "usage": usage}

    clear_blocked_env(monkeypatch)
    monkeypatch.setattr(env_file, "read_key", lambda name: "secret-123")
    monkeypatch.setattr(llm_client, "make_llm_call", lambda p, m, k, schema: fake_call)
    monkeypatch.setattr(time, "sleep", waits.append)  # the script calls time.sleep
    args = argparse.Namespace(max_calls=max_calls, pause_seconds=0.0, stop_at=None)
    verify_candidates.make_calls(items, "groq", model, args)
    return sent, waits


def clear_blocked_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset every blocked variable, so the developer's own shell cannot change a test."""
    for name in llm_client.BLOCKED_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def must_not_be_called(*args: Any) -> Any:
    """Stands in for read_key / make_llm_call where a test proves they are never reached."""
    raise AssertionError("a key was read or a client was built")


def test_make_calls_never_exceeds_max_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = items_for(tmp_path, 5)
    sent, _ = run_make_calls(monkeypatch, items, max_calls=2)
    assert sent == ["p0", "p1"]
    assert [it["path"].exists() for it in items] == [True, True, False, False, False]
    record = read_cached(items[0]["path"])
    assert record is not None and record["case_id"] == "X:0"
    assert record["labels"] == {"A": "id-0"}  # the letter -> id map, kept for audit
    assert record["settings"] == llm_client.settings_for("m") == {"temperature": 0.0, "k": 10}
    assert record["prompt_template_sha256"] == verifier.prompt_template_sha()
    assert record["prompt_sha256"] == hashlib.sha256(b"p0").hexdigest()  # what was sent


def test_make_calls_stops_at_first_error_keeps_cache_and_hides_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = items_for(tmp_path, 5)
    with pytest.raises(SystemExit) as stop:
        run_make_calls(monkeypatch, items, max_calls=5, errors={3: client_error(429, "QUOTA")})
    message = str(stop.value)
    assert message.startswith("STOP after 2 answered calls + 1 failed request(s) (3 requests")
    assert "secret-123" not in message and "[key]" in message
    assert [it["path"].exists() for it in items] == [True, True, False, False, False]


def test_make_calls_refuses_while_a_blocked_variable_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_blocked_env(monkeypatch)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "private-project-name")
    monkeypatch.setattr(env_file, "read_key", must_not_be_called)
    monkeypatch.setattr(llm_client, "make_llm_call", must_not_be_called)
    items = items_for(tmp_path, 2)
    args = argparse.Namespace(max_calls=2, pause_seconds=0.0, stop_at=None)
    with pytest.raises(SystemExit) as stop:
        verify_candidates.make_calls(items, "gemini", "m", args)
    message = str(stop.value)
    assert "GOOGLE_CLOUD_PROJECT" in message and "Unset them for this command" in message
    assert "private-project-name" not in message  # names only, never values
    assert not any(it["path"].exists() for it in items)


def test_make_calls_runs_when_no_blocked_variable_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "shell-key")  # not blocked: the key is never read
    items = items_for(tmp_path, 1)
    assert run_make_calls(monkeypatch, items, max_calls=1)[0] == ["p0"]


def test_max_calls_rejects_negative_values_and_allows_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert verify_candidates.parse_args(["--max-calls", "0"]).max_calls == 0
    assert verify_candidates.parse_args(["--max-calls", "3"]).max_calls == 3
    for bad in ("-1", "x"):
        with pytest.raises(SystemExit):
            verify_candidates.parse_args(["--max-calls", bad])
    assert "must be 0 or more, got -1" in capsys.readouterr().err


def test_provider_option_is_gone() -> None:
    assert verify_candidates.SCORED_PROVIDER == "groq"  # sixth amendment, 2026-12-02
    with pytest.raises(SystemExit):
        verify_candidates.parse_args(["--dry-run", "--provider", "groq"])


def fake_build_items(tmp_path: Path) -> Any:
    """A build_items stand-in: one small fake DEV case per standard, cache files in tmp_path.

    No data/processed file is read (CI has none).
    """

    def build(
        standard: str, provider: str, model: str, step: Any = None, part: str = "dev"
    ) -> list[dict[str, Any]]:
        """One fake item for this standard."""
        return [
            {
                "standard": standard,
                "row": {"case_id": f"{standard}:1", "gold_cre_ids": ["c1"]},
                "shown_ids": ["c1", "c2"],
                "prompt": f"prompt for {standard}",
                "path": tmp_path / f"{slug_of(standard)}.json",
                "id_stripping": {
                    "removed": [("query", "nist-800-53 control", "AC-1")],
                    "texts_checked": 3,
                    "texts_ok": 3,
                },
            }
        ]

    return build


def test_main_without_max_calls_refuses_before_building_a_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(verify_candidates, "build_items", fake_build_items(tmp_path))
    monkeypatch.setattr(env_file, "read_key", must_not_be_called)
    monkeypatch.setattr(llm_client, "make_llm_call", must_not_be_called)
    with pytest.raises(SystemExit, match="a real run needs --max-calls N"):
        verify_candidates.main([])


def test_main_dry_run_reads_no_key_and_builds_no_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(verify_candidates, "build_items", fake_build_items(tmp_path))
    monkeypatch.setattr(env_file, "read_key", must_not_be_called)
    monkeypatch.setattr(llm_client, "make_llm_call", must_not_be_called)
    assert verify_candidates.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "provider groq, model openai/gpt-oss-120b" in out
    assert "API calls a full run would make: 3" in out and "Dry run: no call made." in out
    assert list(tmp_path.iterdir()) == []  # nothing cached, nothing written


def test_main_keeps_the_test_half_locked_before_reading_anything(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(verify_candidates, "build_items", must_not_be_called)
    with pytest.raises(SystemExit, match="TEST half is locked"):
        verify_candidates.main(["--dry-run", "--step", "6", "--split", "test"])
    with pytest.raises(SystemExit, match="needs --reason"):
        verify_candidates.main(["--dry-run", "--step", "6", "--split", "test", "--final-test-run"])
    with pytest.raises(SystemExit, match="step 4 is not run on TEST"):
        verify_candidates.main(
            ["--dry-run", "--split", "test", "--final-test-run", "--reason", "r"]
        )
    # step 6 was adopted over step 5 on DEV, so step 6b runs on TEST in step 5's place
    with pytest.raises(SystemExit, match="step 5 is not run on TEST"):
        verify_candidates.main(
            ["--dry-run", "--step", "5", "--split", "test", "--final-test-run", "--reason", "r"]
        )


def test_main_test_dry_run_counts_test_cases_and_shows_no_metric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen_parts: list[str] = []
    fake = fake_build_items(tmp_path)

    def build(standard: str, provider: str, model: str, step: Any, part: str) -> Any:
        """The fake items, recording which half was asked for."""
        seen_parts.append(part)
        return fake(standard, provider, model, step, part)

    monkeypatch.setattr(verify_candidates, "build_items", build)
    monkeypatch.setattr(env_file, "read_key", must_not_be_called)
    args = ["--dry-run", "--step", "6", "--split", "test", "--final-test-run", "--reason", "r"]
    assert verify_candidates.main(args) == 0
    out = capsys.readouterr().out
    assert seen_parts == ["test", "test", "test"]
    assert "step 6 on TEST" in out and "1 TEST cases, 0 cached, 1 to call" in out
    assert "ceiling" not in out  # no TEST metric before the run is scored
    assert "API calls a full run would make: 3" in out
    assert list(tmp_path.iterdir()) == []


# --- Operational retry on 503/504 (owner, 2026-11-30) ----------------------------------


def test_503_503_then_success_gives_one_answer_and_logs_two_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    items = items_for(tmp_path, 1)
    errors: dict[int, Exception] = {
        1: FakeServerError(503, "UNAVAILABLE"),
        2: FakeServerError(503, "UNAVAILABLE"),
    }
    sent, waits = run_make_calls(monkeypatch, items, max_calls=1, errors=errors)
    assert sent == ["p0", "p0", "p0"]  # the same case, the same prompt, three requests
    assert items[0]["path"].exists()  # one answer, cached
    assert 27 <= waits[0] <= 33 and 54 <= waits[1] <= 66  # about 30 s, then about 60 s
    out = capsys.readouterr().out
    assert "answered calls: 1; requests: 3" in out
    assert "failed requests: 2" in out and out.count("  503  X:0  -> retry") == 2


def test_429_stops_at_once_without_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    items = items_for(tmp_path, 3)
    with pytest.raises(SystemExit) as stop:
        run_make_calls(monkeypatch, items, max_calls=3, errors={1: client_error(429, "QUOTA")})
    message = str(stop.value)
    assert "0 answered calls + 1 failed request(s) (1 requests" in message
    assert "  429  X:0  -> stop" in message and "secret-123" not in message
    assert "429 limit: unclear; retry-after: None s" in message  # no window named: stop
    assert not any(it["path"].exists() for it in items)


@pytest.mark.parametrize("code", [400, 401, 403, 404, 500])
def test_other_errors_stop_at_once_too(
    code: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = items_for(tmp_path, 1)
    with pytest.raises(SystemExit) as stop:
        run_make_calls(monkeypatch, items, max_calls=1, errors={1: FakeServerError(code, "X")})
    assert "(1 requests" in str(stop.value)


def test_a_case_gets_at_most_three_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    items = items_for(tmp_path, 1)
    errors: dict[int, Exception] = {n: FakeServerError(504, "DEADLINE") for n in range(1, 9)}
    with pytest.raises(SystemExit) as stop:
        run_make_calls(monkeypatch, items, max_calls=1, errors=errors)
    message = str(stop.value)
    assert "0 answered calls + 4 failed request(s) (4 requests" in message
    assert message.count("-> retry") == 3 and message.count("-> stop") == 1


def test_hard_cap_on_total_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(verify_candidates, "EXTRA_REQUESTS", 1)  # cap = max_calls + 1 = 2
    items = items_for(tmp_path, 1)
    errors: dict[int, Exception] = {n: FakeServerError(503, "UNAVAILABLE") for n in range(1, 9)}
    with pytest.raises(SystemExit) as stop:
        run_make_calls(monkeypatch, items, max_calls=1, errors=errors)
    assert "hard cap of 2 requests" in str(stop.value) and "(2 requests" in str(stop.value)


def test_default_hard_cap_is_max_calls_plus_ten() -> None:
    assert verify_candidates.EXTRA_REQUESTS == 10
    assert verify_candidates.RETRY_CODES == (503, 504)
    assert verify_candidates.RETRY_WAITS == (30.0, 60.0, 120.0)


def test_status_code_from_attribute_cause_or_message() -> None:
    assert verify_candidates.status_code(FakeServerError(503, "UNAVAILABLE")) == 503
    assert verify_candidates.status_code(client_error(429, "RESOURCE_EXHAUSTED")) == 429
    assert verify_candidates.status_code(RuntimeError("x: 504 DEADLINE_EXCEEDED.")) == 504
    assert verify_candidates.status_code(RuntimeError("connection reset")) is None
    odd = RuntimeError("weird")
    odd.code = 7  # type: ignore[attr-defined]  # not an HTTP status: ignored
    assert verify_candidates.status_code(odd) is None


# --- Groq as the scored model (sixth amendment, owner, 2026-12-02) -----------------------

TPM_MESSAGE = (
    "Rate limit reached for model `openai/gpt-oss-120b` on tokens per minute (TPM): "
    "Limit 8000, Used 7000, Requested 2000."
)
TPD_MESSAGE = (
    "Rate limit reached for model `openai/gpt-oss-120b` on tokens per day (TPD): "
    "Limit 200000, Used 199000, Requested 2500."
)


class FakeGroqError(Exception):
    """Like the groq SDK's APIStatusError: int `.status_code`, text `.code`, `.response`."""

    def __init__(self, status: int, message: str, retry_after: str | None = None) -> None:
        body = f"{{'error': {{'message': '{message}'}}}}"
        super().__init__(f"Error code: {status} - {body} secret-123")
        self.status_code = status
        self.code = "rate_limit_exceeded"  # text, not an int: must not hide status_code
        headers = {"retry-after": retry_after} if retry_after is not None else {}
        self.response = types.SimpleNamespace(headers=headers)


def test_scored_model_is_groq_gpt_oss_120b() -> None:
    assert verify_candidates.SCORED_PROVIDER == "groq"
    assert llm_client.MODELS["groq"] == "openai/gpt-oss-120b"
    assert verify_candidates.TOKENS_PER_MINUTE == {"openai/gpt-oss-120b": 8000}


def test_groq_shell_variables_are_blocked() -> None:
    groq = {"GROQ_BASE_URL", "GROQ_CUSTOM_HEADERS", "GROQ_API_BASE", "GROQ_PROXY"}
    assert groq <= set(llm_client.BLOCKED_ENV_VARS)


def test_status_code_reads_groq_errors() -> None:
    assert verify_candidates.status_code(FakeGroqError(503, "over capacity")) == 503
    assert verify_candidates.status_code(FakeGroqError(429, TPM_MESSAGE)) == 429
    wrapped = RuntimeError("wrapped")
    wrapped.__cause__ = FakeGroqError(504, "timeout")
    assert verify_candidates.status_code(wrapped) == 504
    assert verify_candidates.status_code(RuntimeError("Error code: 429 - {...}")) == 429


@pytest.mark.parametrize(
    ("message", "window"),
    [
        (TPM_MESSAGE, "minute"),
        ("... requests per minute (RPM): Limit 30 ...", "minute"),
        (TPD_MESSAGE, "day"),
        ("... requests per day (RPD): Limit 1000 ...", "day"),
        ("quota exceeded", None),
    ],
)
def test_rate_limit_window(message: str, window: str | None) -> None:
    assert verify_candidates.rate_limit_window(FakeGroqError(429, message)) == window


def test_retry_after_seconds() -> None:
    assert verify_candidates.retry_after_seconds(FakeGroqError(429, TPM_MESSAGE, "7")) == 7.0
    assert verify_candidates.retry_after_seconds(FakeGroqError(429, TPM_MESSAGE)) is None
    assert verify_candidates.retry_after_seconds(FakeGroqError(429, TPM_MESSAGE, "soon")) is None
    wrapped = RuntimeError("wrapped")
    wrapped.__cause__ = FakeGroqError(429, TPD_MESSAGE, "3600")
    assert verify_candidates.retry_after_seconds(wrapped) == 3600.0


def test_token_pause() -> None:
    assert verify_candidates.token_pause(3600, 8000) == pytest.approx(30.0)  # 60*3600/7200
    assert verify_candidates.token_pause(None, 8000) == 60.0  # no usage: a full minute
    assert verify_candidates.token_pause(0, 8000) == 60.0
    assert verify_candidates.token_pause(3600, None) == 0.0  # no known limit (Gemini)


def test_calls_are_spaced_by_the_tokens_each_answer_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = items_for(tmp_path, 3)
    _, waits = run_make_calls(
        monkeypatch, items, 3, model="openai/gpt-oss-120b", usage={"total_tokens": 3600}
    )
    assert waits == [pytest.approx(30.0)] * 2  # before calls 2 and 3; never before call 1
    _, waits = run_make_calls(monkeypatch, items_for(tmp_path / "b", 2), 2, model="m")
    assert waits == [0.0]  # no token limit known for "m": only --pause-seconds (0 here)


def test_per_minute_429_waits_retry_after_then_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    items = items_for(tmp_path, 1)
    errors: dict[int, Exception] = {1: FakeGroqError(429, TPM_MESSAGE, "7")}
    sent, waits = run_make_calls(monkeypatch, items, 1, errors=errors)
    assert sent == ["p0", "p0"] and waits == [8.0]  # retry-after + 1 s, then the same case
    out = capsys.readouterr().out
    assert "answered calls: 1; requests: 2" in out and "  429  X:0  -> retry 1 of 3" in out


def test_per_day_429_stops_with_its_retry_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = items_for(tmp_path, 2)
    errors: dict[int, Exception] = {2: FakeGroqError(429, TPD_MESSAGE, "3600")}
    with pytest.raises(SystemExit) as stop:
        run_make_calls(monkeypatch, items, 2, errors=errors)
    message = str(stop.value)
    assert "1 answered calls + 1 failed request(s) (2 requests" in message
    assert "429 limit: day; retry-after: 3600.0 s" in message
    assert "  429  X:1  -> stop" in message and "secret-123" not in message
    assert [it["path"].exists() for it in items] == [True, False]


def test_groq_client_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("langchain_groq")
    clear_blocked_env(monkeypatch)
    model = llm_client.make_chat_model("groq", "openai/gpt-oss-120b", "repo-key")
    # _default_params is private API (langchain-groq 1.2.1 pinned): what each request sends
    params = model._default_params
    assert params["max_tokens"] == llm_client.GROQ_MAX_TOKENS == 4000
    assert params["temperature"] == 1e-8  # langchain-groq replaces 0 by 1e-8
    assert params["reasoning_effort"] is None  # not set: Groq's default
    assert llm_client.settings_for("openai/gpt-oss-120b") == {
        "temperature": 1e-8,
        "k": 10,
        "max_tokens": 4000,
        "reasoning_effort": None,
        "structured_output": "json_schema, strict",
    }


def test_groq_structured_output_is_strict_json_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("langchain_groq")
    clear_blocked_env(monkeypatch)
    options = llm_client.structured_output_options("groq")
    assert options == {"method": "json_schema", "strict": True, "include_raw": True}
    model = llm_client.make_chat_model("groq", "openai/gpt-oss-120b", "repo-key")
    plain = {k: v for k, v in options.items() if k != "include_raw"}
    # .first.kwargs is what langchain-groq 1.2.1 binds to every request
    fmt = model.with_structured_output(verifier.Verification, **plain).first.kwargs[
        "response_format"
    ]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    schema = fmt["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    item = schema["properties"]["judgements"]["items"]
    assert item["additionalProperties"] is False
    assert item["required"] == ["label", "verdict", "confidence"]
    assert item["properties"]["label"]["enum"] == list(verifier.LABELS)


def test_make_llm_call_asks_each_provider_for_its_structured_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for provider, expected in [
        ("groq", {"method": "json_schema", "strict": True, "include_raw": True}),
        ("gemini", {"include_raw": True}),
    ]:
        fake = FakeChatModel()
        monkeypatch.setattr(llm_client, "make_chat_model", lambda p, m, k, fake=fake: fake)
        llm_client.make_llm_call(provider, "m", "k")
        assert fake.options == expected


@pytest.mark.parametrize(
    ("metadata", "truncated"),
    [
        ({"finish_reason": "length"}, True),
        ({"finish_reason": "MAX_TOKENS"}, True),
        ({"finish_reason": "stop"}, False),
        ({"finish_reason": "STOP"}, False),
        ({}, False),
    ],
)
def test_truncation_error(metadata: dict[str, Any], truncated: bool) -> None:
    assert (llm_client.truncation_error(metadata) is not None) == truncated


def test_a_truncated_answer_is_malformed_even_if_it_parsed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CutRaw(FakeRaw):
        response_metadata = {"finish_reason": "length"}

    class CutStructured(FakeStructured):
        def invoke(self, prompt: str) -> dict[str, Any]:
            return {**super().invoke(prompt), "raw": CutRaw()}

    fake = FakeChatModel(CutStructured())
    monkeypatch.setattr(llm_client, "make_chat_model", lambda p, m, k: fake)
    record = llm_client.make_llm_call("groq", "m", "k")("prompt")
    assert record["parsed"] is None
    assert record["parsing_error"].startswith("truncated: finish reason 'length'")
