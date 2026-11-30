"""Keys, cache and the call loop of the LLM verifier. No network: the call is a fake."""

import argparse
from pathlib import Path
from typing import Any

import pytest

from compliance_mapper import env_file, llm_client
from compliance_mapper.env_file import parse_env_text, read_key
from compliance_mapper.llm_cache import cache_key, cache_path, read_cached, write_cached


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
    base = cache_key("gemini", "m", "prompt", "v1")
    assert base == cache_key("gemini", "m", "prompt", "v1")
    others = [
        cache_key("groq", "m", "prompt", "v1"),
        cache_key("gemini", "m2", "prompt", "v1"),
        cache_key("gemini", "m", "prompt!", "v1"),
        cache_key("gemini", "m", "prompt", "v2"),
    ]
    assert base not in others and len(set(others)) == 4


def test_cache_round_trip(tmp_path: Path) -> None:
    path = cache_path(tmp_path / "gemini", "abc")
    assert read_cached(path) is None
    write_cached(path, {"parsed": None, "parsing_error": "bad"})
    assert read_cached(path) == {"parsed": None, "parsing_error": "bad"}


@pytest.mark.parametrize(
    ("provider", "module", "field"),
    [
        ("gemini", "langchain_google_genai", "google_api_key"),
        ("groq", "langchain_groq", "groq_api_key"),
    ],
)
def test_client_uses_the_explicit_key_even_if_the_shell_has_others(
    provider: str, module: str, field: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip(module)
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.setenv(name, f"shell-{name}")
    model = llm_client.make_chat_model(provider, llm_client.MODELS[provider], "repo-key")
    assert getattr(model, field).get_secret_value() == "repo-key"
    # langchain-groq 1.2.1 replaces temperature 0 by 1e-8 when it builds the client.
    assert model.temperature <= 1e-8
    assert model.max_retries == 0  # one request per call: the dry-run count is exact


def items_for(tmp_path: Path, n: int) -> list[dict[str, Any]]:
    """n fake work items, each with its own cache file in tmp_path."""
    return [
        {"prompt": f"p{i}", "path": tmp_path / f"{i}.json", "row": {"case_id": f"X:{i}"}}
        for i in range(n)
    ]


def run_make_calls(
    monkeypatch: pytest.MonkeyPatch, items: list[dict[str, Any]], max_calls: int, fail_at: int
) -> list[str]:
    """Run make_calls with a fake key and a fake call that fails on call number fail_at."""
    from scripts import verify_candidates

    sent: list[str] = []

    def fake_call(prompt: str) -> dict[str, Any]:
        sent.append(prompt)
        if len(sent) == fail_at:
            raise RuntimeError("429 quota exceeded for key secret-123")
        return {"parsed": {"judgements": []}, "parsing_error": None, "raw_text": "", "usage": None}

    monkeypatch.setattr(env_file, "read_key", lambda name: "secret-123")
    monkeypatch.setattr(llm_client, "make_llm_call", lambda p, m, k: fake_call)
    args = argparse.Namespace(max_calls=max_calls, pause_seconds=0.0, stop_at=None)
    verify_candidates.make_calls(items, "gemini", "m", args)
    return sent


def test_make_calls_never_exceeds_max_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = items_for(tmp_path, 5)
    sent = run_make_calls(monkeypatch, items, max_calls=2, fail_at=99)
    assert sent == ["p0", "p1"]
    assert [it["path"].exists() for it in items] == [True, True, False, False, False]
    assert read_cached(items[0]["path"])["case_id"] == "X:0"  # type: ignore[index]


def test_make_calls_stops_at_first_error_keeps_cache_and_hides_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = items_for(tmp_path, 5)
    with pytest.raises(SystemExit) as stop:
        run_make_calls(monkeypatch, items, max_calls=5, fail_at=3)
    assert "STOP after 2 calls" in str(stop.value)
    assert "secret-123" not in str(stop.value) and "[key]" in str(stop.value)
    assert [it["path"].exists() for it in items] == [True, True, False, False, False]
