"""The TEST-half lock shared by run_eval, cache_candidates and verify_candidates.

EVAL-RULES section 4: the TEST half is scored once, at the end, and every look at it is
logged with a reason. These tests need no database, model or network: anything that would
load the embedding model is replaced by a function that fails the test if it is called.
"""

from pathlib import Path
from typing import Any

import pytest

from compliance_mapper import config
from scripts import cache_candidates
from scripts.run_eval import log_test_access, refuse_locked_test


def must_not_load(*args: Any, **kwargs: Any) -> Any:
    """Stands in for the embedding model where a test proves it is never loaded."""
    raise AssertionError("the embedding model was loaded")


def test_the_lock_needs_the_flag_and_a_reason_for_test_only() -> None:
    refuse_locked_test("dev", False, "")  # DEV is never locked
    with pytest.raises(SystemExit, match="TEST half is locked"):
        refuse_locked_test("test", False, "a reason")
    with pytest.raises(SystemExit, match="needs --reason"):
        refuse_locked_test("test", True, "   ")
    refuse_locked_test("test", True, "the final run")


def test_log_test_access_appends_one_tab_separated_line(tmp_path: Path) -> None:
    log_test_access(tmp_path, "cache_candidates cwe", "step-1b candidates cached", "final")
    log_test_access(tmp_path, "cache_candidates nist", "step-1b candidates cached", "final")
    lines = (tmp_path / "test" / "test-runs.log").read_text().splitlines()
    assert len(lines) == 2
    expected = ["cache_candidates cwe", "step-1b candidates cached", "reason=final"]
    assert lines[0].split("\t")[1:] == expected


def test_cache_candidates_refuses_test_without_the_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cache_candidates, "BgeM3Embedder", must_not_load)
    with pytest.raises(SystemExit, match="TEST half is locked"):
        cache_candidates.main(["--split", "test"])


def test_cache_candidates_needs_the_test_step1b_results_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(cache_candidates, "TEST_CANDIDATE_DIR", tmp_path / "step1b-test")
    monkeypatch.setattr(cache_candidates, "BgeM3Embedder", must_not_load)
    with pytest.raises(SystemExit, match="run step 1b on this half first"):
        cache_candidates.main(["--split", "test", "--final-test-run", "--reason", "r"])
    assert list(tmp_path.iterdir()) == []  # nothing written, nothing logged


def test_test_candidates_and_reference_results_live_apart_from_dev(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    assert cache_candidates.candidate_dir("test") != cache_candidates.candidate_dir("dev")
    assert cache_candidates.candidate_dir("dev") == cache_candidates.CANDIDATE_DIR
    assert cache_candidates.step1b_result_path("CWE", "test").parent == tmp_path / "test"
    assert cache_candidates.step1b_result_path("CWE", "dev").parent == tmp_path
    assert set(cache_candidates.STEP1B_TEST_RESULTS) == set(cache_candidates.STEP1B_RESULTS)


def test_cache_candidates_never_overwrites_test_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "step1b-test"
    out.mkdir()
    (out / "cwe.jsonl").write_text("{}\n")
    monkeypatch.setattr(cache_candidates, "TEST_CANDIDATE_DIR", out)
    monkeypatch.setattr(cache_candidates, "BgeM3Embedder", must_not_load)
    with pytest.raises(SystemExit, match="TEST candidates already cached"):
        cache_candidates.main(["--split", "test", "--final-test-run", "--reason", "r"])
    assert (out / "cwe.jsonl").read_text() == "{}\n"
