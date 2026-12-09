"""Which LLMs the live service uses: Groq only, unless .env switches the Gemini fallback on.

Owner decision (2026-12-03): live sessions use Groq only; the Gemini fallback is off
unless .env says LIVE_GEMINI_FALLBACK=on, and the start-up log names the active
providers. No network and no real key: make_llm_call is replaced by a fake, and each test
writes its own .env in a temporary folder.
"""

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("langgraph.checkpoint.postgres")

from compliance_mapper import env_file as env_reader  # noqa: E402
from compliance_mapper import live_wiring  # noqa: E402
from compliance_mapper.llm_client import MODELS  # noqa: E402
from compliance_mapper.verifier import VerificationAbstain  # noqa: E402

GROQ = f"groq/{MODELS['groq']}"
GEMINI = f"gemini/{MODELS['gemini']}"


def fake_maker(built: list[tuple[str, str]]) -> Any:
    """A stand-in for llm_client.make_llm_call that records (provider, key) and calls nothing."""

    def make(provider: str, model: str, api_key: str, schema: Any) -> Any:
        """Record which key this provider got; return a call that is never used.

        Every live LLM must answer in prompt v4's schema (judgements and none_fit).
        """
        assert schema is VerificationAbstain
        built.append((provider, api_key))
        return lambda prompt: {"parsed": None, "parsing_error": None}

    return make


def env_file(tmp_path: Path, text: str) -> Path:
    """A .env file with the given lines (made-up values only)."""
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def built(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Every test here uses the fake make_llm_call; the list shows what it built."""
    record: list[tuple[str, str]] = []
    monkeypatch.setattr(live_wiring, "make_llm_call", fake_maker(record))
    return record


@pytest.mark.parametrize("value", ["", "off"])
def test_gemini_fallback_is_off_when_the_switch_is_empty_or_off(value: str) -> None:
    assert live_wiring.gemini_fallback_on({"LIVE_GEMINI_FALLBACK": value}) is False


def test_gemini_fallback_is_off_when_the_switch_is_missing() -> None:
    assert live_wiring.gemini_fallback_on({"GEMINI_API_KEY": "made-up"}) is False


def test_gemini_fallback_is_on_only_for_on() -> None:
    assert live_wiring.gemini_fallback_on({"LIVE_GEMINI_FALLBACK": "on"}) is True


def test_a_typo_in_the_switch_is_refused_instead_of_meaning_off() -> None:
    with pytest.raises(ValueError, match="LIVE_GEMINI_FALLBACK"):
        live_wiring.gemini_fallback_on({"LIVE_GEMINI_FALLBACK": "yes"})


def test_a_gemini_key_alone_leaves_the_service_on_groq_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = env_file(tmp_path, "GROQ_API_KEY=made-up-groq\nGEMINI_API_KEY=made-up-gemini\n")
    names = [name for name, _call in live_wiring.live_llms(env)]
    assert names == [GROQ]
    assert "Gemini fallback: off" in capsys.readouterr().err


def test_the_switch_adds_gemini_after_groq(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], built: list[tuple[str, str]]
) -> None:
    env = env_file(
        tmp_path,
        "GROQ_API_KEY=made-up-groq\nGEMINI_API_KEY=made-up-gemini\nLIVE_GEMINI_FALLBACK=on\n",
    )
    names = [name for name, _call in live_wiring.live_llms(env)]
    assert names == [GROQ, GEMINI]
    assert built == [("groq", "made-up-groq"), ("gemini", "made-up-gemini")]
    err = capsys.readouterr().err
    assert "Gemini fallback: on" in err
    assert "made-up-gemini" not in err


def test_the_switch_without_a_gemini_key_stops_the_start(tmp_path: Path) -> None:
    env = env_file(tmp_path, "GROQ_API_KEY=made-up-groq\nLIVE_GEMINI_FALLBACK=on\n")
    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        live_wiring.live_llms(env)


def test_the_status_line_names_the_active_providers() -> None:
    assert live_wiring.llm_status_line([GROQ], False) == (
        f"LLM providers active: groq; models in order: ['{GROQ}']; tracing: False"
    )
    assert live_wiring.llm_status_line([GROQ, GEMINI], True).startswith(
        "LLM providers active: groq, gemini;"
    )


def test_a_copy_of_env_example_leaves_the_fallback_off() -> None:
    """The template every .env starts from has the switch empty, which means off."""
    example = Path(__file__).parent.parent / ".env.example"
    values = env_reader.parse_env_text(example.read_text(encoding="utf-8"))
    assert "LIVE_GEMINI_FALLBACK" in values
    assert live_wiring.gemini_fallback_on(values) is False


def test_the_switch_in_the_shell_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only .env counts: LIVE_GEMINI_FALLBACK=on in the shell does not add Gemini."""
    monkeypatch.setenv("LIVE_GEMINI_FALLBACK", "on")
    env = env_file(tmp_path, "GROQ_API_KEY=made-up-groq\nGEMINI_API_KEY=made-up-gemini\n")
    names = [name for name, _call in live_wiring.live_llms(env)]
    assert names == [GROQ]
