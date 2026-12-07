"""The no-metric checks of the final TEST run (scripts/check_test_setup.py), on made-up runs."""

import json
from pathlib import Path

import pytest

from compliance_mapper import config
from scripts import check_test_setup
from scripts.compare_steps import runs_of
from scripts.make_ablation import CWE, ISO, NIST
from scripts.make_test_report import TEST_STEPS
from tests.test_make_test_report import fake_result, write


def test_config_differences_ignore_only_the_split() -> None:
    dev = {"method": "hybrid", "rrf_k": 60, "split": {"part": "dev"}}
    assert check_test_setup.config_differences(dev, {**dev, "split": {"part": "test"}}) == []
    assert check_test_setup.config_differences(dev, {**dev, "rrf_k": 61}) == ["rrf_k"]
    assert check_test_setup.config_differences(dev, {"method": "hybrid"}) == ["rrf_k"]


def test_rankings_pass_only_on_identical_top_10(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write(tmp_path / "a.json", fake_result("a", CWE, "dev", hit=True))
    write(tmp_path / "b.json", fake_result("b", CWE, "dev", hit=True))
    write(tmp_path / "c.json", fake_result("c", CWE, "dev", hit=False))
    assert (
        check_test_setup.main(["rankings", str(tmp_path / "a.json"), str(tmp_path / "b.json")]) == 0
    )
    assert (
        check_test_setup.main(["rankings", str(tmp_path / "a.json"), str(tmp_path / "c.json")]) == 1
    )
    out = capsys.readouterr().out
    assert "4 shared cases, 0 with a different top 10" in out
    assert "recall" not in out  # counts only, never a metric


def test_configs_finds_a_mistyped_test_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    steps = {label: runs for label, _change, runs in TEST_STEPS}
    for label in check_test_setup.CHECKED_STEPS:
        for standard in (NIST, ISO, CWE):
            dev = fake_result(runs_of(label)[standard], standard, "dev", hit=True)
            test = fake_result(steps[label][standard], standard, "test", hit=False)
            write(tmp_path / f"{runs_of(label)[standard]}.json", dev)
            write(tmp_path / "test" / f"{steps[label][standard]}.json", test)
    assert check_test_setup.main(["configs"]) == 0
    wrong = fake_result(steps["step 1b"][CWE], CWE, "test", hit=False)
    wrong["config"]["rrf_k"] = 61
    write(tmp_path / "test" / f"{steps['step 1b'][CWE]}.json", wrong)
    assert check_test_setup.main(["configs"]) == 1
    out = capsys.readouterr().out
    assert "DIFFERS: rrf_k" in out and "recall" not in out


def write_candidates(folder: Path, lists: dict[str, list[str]]) -> None:
    """One fake candidate folder: the same {case_id: ids} in each standard's file."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("nist-800-53-v5.jsonl", "iso-27001.jsonl", "cwe.jsonl"):
        rows = [
            {"case_id": case, "candidates": [[cre, 1.0 / (i + 1)] for i, cre in enumerate(ids)]}
            for case, ids in lists.items()
        ]
        (folder / name).write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_candidates_pass_only_when_every_top_10_is_the_same(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = [f"c{i}" for i in range(12)]
    swapped_after_10 = ids[:10] + [ids[11], ids[10]]
    swapped_in_10 = [ids[1], ids[0], *ids[2:]]
    write_candidates(tmp_path / "a", {"x": ids, "y": ids})
    write_candidates(tmp_path / "b", {"x": ids, "y": swapped_after_10})
    write_candidates(tmp_path / "c", {"x": ids, "y": swapped_in_10})
    write_candidates(tmp_path / "d", {"x": ids})
    a, b, c, d = (str(tmp_path / n) for n in "abcd")
    assert check_test_setup.main(["candidates", a, b]) == 0  # only beyond the top 10
    out = capsys.readouterr().out
    assert "0 with a different top 10, 1 with a different top 50" in out
    assert "recall" not in out  # counts only, never a metric
    assert check_test_setup.main(["candidates", a, c]) == 1
    assert check_test_setup.main(["candidates", a, d]) == 1  # a case missing in one file
    assert "1 in only one file" in capsys.readouterr().out
    assert check_test_setup.main(["candidates", a, str(tmp_path / "missing")]) == 1
