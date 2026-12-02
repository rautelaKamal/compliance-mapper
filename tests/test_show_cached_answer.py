"""The smoke checks in scripts.show_cached_answer (owner, 2026-12-01). No network, no data."""

from pathlib import Path
from typing import Any

import pytest

from compliance_mapper.llm_cache import sha256_text, write_cached
from compliance_mapper.verifier import LABELS
from scripts import show_cached_answer, verify_candidates
from scripts.cache_candidates import STANDARDS

IDS = [f"{n:03d}-000" for n in range(12)]  # 12 candidates: 10 shown, 2 after them


def ten_candidate_item(tmp_path: Path) -> dict[str, Any]:
    """A real work item (verify_candidates.make_item) with 10 shown candidates, no ids."""
    row = {
        "case_id": "X:1",
        "gold_cre_ids": [IDS[0]],
        "query_text": "Lock the session after inactivity",
        "candidates": [[c, 0.1] for c in IDS],
    }
    texts = {c: f"Topic {n}\nSome linked text about topic {n}." for n, c in enumerate(IDS)}
    item = verify_candidates.make_item("X", row, texts, "gemini", "m")
    item["path"] = tmp_path / "x.json"
    return item


def good_record(item: dict[str, Any]) -> dict[str, Any]:
    """A cached answer that passes every check: right sha, each letter judged once."""
    judgements = [{"label": label, "verdict": "no_match", "confidence": 0.1} for label in LABELS]
    return {
        "prompt_sha256": sha256_text(item["prompt"]),
        "parsed": {"judgements": judgements},
        "parsing_error": None,
        "raw_text": "{}",
        "response_metadata": {},
        "usage": {},
    }


def failed_checks(item: dict[str, Any], record: dict[str, Any]) -> list[str]:
    """The names of the checks that fail."""
    return [check for check, passed in show_cached_answer.smoke_checks(item, record) if not passed]


def test_a_good_answer_passes_all_four_checks(tmp_path: Path) -> None:
    item = ten_candidate_item(tmp_path)
    checks = show_cached_answer.smoke_checks(item, good_record(item))
    assert len(checks) == 4 and all(passed for _, passed in checks)


def test_an_answer_for_another_prompt_fails_the_sha_check(tmp_path: Path) -> None:
    item = ten_candidate_item(tmp_path)
    record = {**good_record(item), "prompt_sha256": sha256_text("another prompt")}
    assert failed_checks(item, record) == ["prompt sha256 matches the stored one"]


def test_a_missing_or_repeated_letter_fails_well_formed_and_letters(tmp_path: Path) -> None:
    item = ten_candidate_item(tmp_path)
    record = good_record(item)
    judgements = record["parsed"]["judgements"]
    missing = {**record, "parsed": {"judgements": judgements[:9]}}
    repeated = {**record, "parsed": {"judgements": [*judgements[:9], judgements[0]]}}
    for bad in (missing, repeated):
        assert failed_checks(item, bad) == [
            "answer well-formed",
            "all 10 letters judged exactly once",
        ]


def test_an_unparsed_answer_fails_well_formed_and_letters(tmp_path: Path) -> None:
    item = ten_candidate_item(tmp_path)
    record = {**good_record(item), "parsed": None, "parsing_error": "bad json"}
    assert failed_checks(item, record) == [
        "answer well-formed",
        "all 10 letters judged exactly once",
    ]


def test_fewer_than_ten_shown_candidates_fails_the_letters_check(tmp_path: Path) -> None:
    item = ten_candidate_item(tmp_path)
    item["labels"] = {label: item["labels"][label] for label in LABELS[:9]}
    record = good_record(item)
    record["parsed"]["judgements"] = record["parsed"]["judgements"][:9]
    assert failed_checks(item, record) == ["all 10 letters judged exactly once"]


@pytest.mark.parametrize("leftover", ["See AC-17.", "WSTG-SESS-01", "C7", "5.1.2.2"])
def test_an_id_left_in_the_prompt_fails_the_id_check(tmp_path: Path, leftover: str) -> None:
    item = ten_candidate_item(tmp_path)
    item["prompt"] += f"\n{leftover}"
    record = good_record(item)  # sha of the changed prompt, so only the id check fails
    assert failed_checks(item, record) == ["no ids in the prompt"]


def only_in_first_standard(item: dict[str, Any]) -> Any:
    """A build_items stand-in: the item for the first standard, nothing for the others."""

    def build(standard: str, provider: str, model: str, step: Any = None) -> list[dict[str, Any]]:
        """[item] for STANDARDS[0], else []."""
        return [item] if standard == STANDARDS[0] else []

    return build


def test_check_mode_exits_0_when_every_check_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    item = ten_candidate_item(tmp_path)
    write_cached(item["path"], good_record(item))
    monkeypatch.setattr(show_cached_answer, "build_items", only_in_first_standard(item))
    assert show_cached_answer.main(["--check"]) == 0
    assert "smoke checks: PASS (1 of 1 case(s) pass)" in capsys.readouterr().out


def test_check_mode_exits_1_on_a_failed_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    item = ten_candidate_item(tmp_path)
    write_cached(item["path"], {**good_record(item), "prompt_sha256": "x"})
    monkeypatch.setattr(show_cached_answer, "build_items", only_in_first_standard(item))
    assert show_cached_answer.main(["--check"]) == 1
    out = capsys.readouterr().out
    assert "check FAIL: prompt sha256 matches the stored one" in out
    assert "smoke checks: FAIL (0 of 1 case(s) pass)" in out


def test_check_mode_exits_1_when_nothing_is_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = ten_candidate_item(tmp_path)  # its cache file is never written
    monkeypatch.setattr(show_cached_answer, "build_items", only_in_first_standard(item))
    assert show_cached_answer.main(["--check"]) == 1
    assert show_cached_answer.main([]) == 0  # without --check, showing nothing is fine
