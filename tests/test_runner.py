"""Tests for the eval runner (result shape, determinism) and the run_eval CLI end to end."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from compliance_mapper.contracts import SearchFn
from compliance_mapper.eval_cases import EvalCase
from compliance_mapper.runner import (
    format_table,
    result_to_json,
    run_eval,
    write_result,
)
from scripts.run_eval import main

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = Path(__file__).parent / "fixtures" / "tiny"
CONFIG = {"search": "stub", "model": "none"}


def make_case(section_id: str, gold: list[str], standard: str = "STD") -> EvalCase:
    """Build an eval case whose query text is just 'q-<section_id>'."""
    return EvalCase(
        case_id=f"{standard}:{section_id}",
        standard_name=standard,
        section_id=section_id,
        query_text=f"q-{section_id}",
        gold_cre_ids=gold,
    )


def stub_search(answers: dict[str, list[tuple[str, float]]], seen: list[str]) -> SearchFn:
    """Return a SearchFn that looks up fixed answers by query and records exclude_standard."""

    def search(query_text: str, k: int, exclude_standard: str) -> list[tuple[str, float]]:
        seen.append(exclude_standard)
        return answers[query_text][:k]

    return search


# Three hand-worked cases:
# A: gold={t1}, retrieved=[t1, t2]               -> rank 1: r@1=1, r@5=1, r@10=1, RR=1
# B: gold={t3, t4}, retrieved=[x1..x5, t3]       -> rank 6: r@1=0, r@5=0, r@10=1/2, RR=1/6
# C: gold={t5}, retrieved=[x1]                   -> miss:   r@1=0, r@5=0, r@10=0, RR=0
# mean recall@1  = (1 + 0 + 0) / 3   = 0.333333
# mean recall@5  = (1 + 0 + 0) / 3   = 0.333333
# mean recall@10 = (1 + 0.5 + 0) / 3 = 0.5
# MRR            = (1 + 1/6 + 0) / 3 = 7/18 = 0.388889
CASES = [make_case("A", ["t1"]), make_case("B", ["t3", "t4"]), make_case("C", ["t5"])]
ANSWERS = {
    "q-A": [("t1", 0.9), ("t2", 0.8)],
    "q-B": [("x1", 0.9), ("x2", 0.8), ("x3", 0.7), ("x4", 0.6), ("x5", 0.5), ("t3", 0.4)],
    "q-C": [("x1", 0.3)],
}


def test_metrics_match_hand_worked_numbers() -> None:
    result = run_eval(CASES, stub_search(ANSWERS, []), "STD", 10, "unit", CONFIG)
    assert result["metrics"] == {
        "n_cases": 3,
        "recall@1": 0.333333,
        "recall@5": 0.333333,
        "recall@10": 0.5,
        "mrr": 0.388889,
    }
    assert [c["first_hit_rank"] for c in result["cases"]] == [1, 6, None]


def test_result_has_the_contract_shape() -> None:
    result = run_eval(CASES, stub_search(ANSWERS, []), "STD", 10, "unit", CONFIG)
    assert set(result) == {"run_name", "config", "metrics", "metrics_ci", "ci_method", "cases"}
    assert set(result["metrics_ci"]) == {"recall@1", "recall@5", "recall@10", "mrr"}
    assert result["ci_method"]["n_resamples"] == 1000
    assert result["run_name"] == "unit"
    assert result["config"] == {"search": "stub", "model": "none", "standard": "STD", "k_max": 10}
    assert result["cases"][0] == {
        "case_id": "STD:A",
        "gold_cre_ids": ["t1"],
        "retrieved": [["t1", 0.9], ["t2", 0.8]],
        "first_hit_rank": 1,
    }


def test_every_search_gets_the_cases_standard_as_exclude_standard() -> None:
    seen: list[str] = []
    run_eval(CASES, stub_search(ANSWERS, seen), "STD", 10, "unit", CONFIG)
    assert seen == ["STD", "STD", "STD"]


def test_scores_are_rounded_and_ties_ordered_by_cre_id() -> None:
    # The search returns b before a with equal scores: the runner re-orders to a, b.
    # 0.1234564999 rounds to 0.123456, 0.12345650001 rounds to 0.123457.
    answers = {"q-A": [("b", 0.1234564999), ("a", 0.1234564999), ("c", 0.12345650001)]}
    result = run_eval([make_case("A", ["a"])], stub_search(answers, []), "STD", 10, "u", CONFIG)
    assert result["cases"][0]["retrieved"] == [["c", 0.123457], ["a", 0.123456], ["b", 0.123456]]


def test_retrieved_is_cut_at_k_max() -> None:
    # A search that ignores k and returns 12 results is still cut to k_max=10.
    answers = {"q-A": [(f"t{i:02d}", 1.0 - i / 100) for i in range(12)]}

    def greedy_search(query_text: str, k: int, exclude_standard: str) -> list[tuple[str, float]]:
        return answers[query_text]

    result = run_eval([make_case("A", ["t00"])], greedy_search, "STD", 10, "u", CONFIG)
    assert len(result["cases"][0]["retrieved"]) == 10


def test_cases_are_written_in_case_id_order() -> None:
    reversed_cases = list(reversed(CASES))
    result = run_eval(reversed_cases, stub_search(ANSWERS, []), "STD", 10, "u", CONFIG)
    assert [c["case_id"] for c in result["cases"]] == ["STD:A", "STD:B", "STD:C"]


def test_mixed_standards_are_rejected() -> None:
    cases = [make_case("A", ["t1"]), make_case("B", ["t3"], standard="OTHER")]
    with pytest.raises(ValueError):
        run_eval(cases, stub_search(ANSWERS, []), "STD", 10, "u", CONFIG)


def test_exclude_standard_must_be_the_cases_standard() -> None:
    with pytest.raises(ValueError):
        run_eval(CASES, stub_search(ANSWERS, []), "OTHER", 10, "u", CONFIG)


def test_no_cases_is_rejected() -> None:
    with pytest.raises(ValueError):
        run_eval([], stub_search(ANSWERS, []), "STD", 10, "u", CONFIG)


def test_k_max_below_ten_is_rejected() -> None:
    # The result always reports recall@10, which needs at least 10 results.
    with pytest.raises(ValueError):
        run_eval(CASES, stub_search(ANSWERS, []), "STD", 5, "u", CONFIG)


def test_config_that_contradicts_the_run_is_rejected() -> None:
    with pytest.raises(ValueError):
        run_eval(CASES, stub_search(ANSWERS, []), "STD", 10, "u", {"standard": "OTHER"})


def test_same_inputs_give_byte_identical_json() -> None:
    first = run_eval(CASES, stub_search(ANSWERS, []), "STD", 10, "u", CONFIG)
    second = run_eval(CASES, stub_search(ANSWERS, []), "STD", 10, "u", CONFIG)
    assert result_to_json(first) == result_to_json(second)


def test_write_result_uses_sorted_keys_indent_and_newline(tmp_path: Path) -> None:
    result = run_eval(CASES, stub_search(ANSWERS, []), "STD", 10, "u", CONFIG)
    path = tmp_path / "sub" / "u.json"
    write_result(result, path)
    text = path.read_text(encoding="utf-8")
    assert text.endswith("}\n")
    assert text.startswith('{\n  "cases": [')  # "cases" sorts first, 2-space indent
    assert json.loads(text) == result


def test_format_table_shows_the_headline_numbers() -> None:
    result = run_eval(CASES, stub_search(ANSWERS, []), "STD", 10, "u", CONFIG)
    table = format_table(result)
    assert "n_cases" in table and "recall@10" in table and "mrr" in table
    assert "0.3333" in table and "0.5000" in table and "0.3889" in table


# --split all reads the TEST half too, so it needs the unlock (EVAL-RULES section 4).
ALL = ("--split", "all", "--final-test-run", "--reason", "unit test")


def run_cli(tmp_path: Path, run_name: str, *extra: str) -> Path:
    """Run the CLI on the tiny fixture with the numpy backend and fake embedder.

    extra must include the --split part (and the unlock for test or all).
    """
    exit_code = main(
        [
            "--standard",
            "ASVS",
            "--run-name",
            run_name,
            "--backend",
            "numpy",
            "--embedder",
            "fake",
            "--data-dir",
            str(FIXTURE),
            "--results-dir",
            str(tmp_path),
            *("--splits-dir", str(FIXTURE / "splits")),
            *extra,
        ]
    )
    assert exit_code == 0
    test_path = tmp_path / "test" / f"{run_name}.json"
    return test_path if test_path.exists() else tmp_path / f"{run_name}.json"


def test_cli_end_to_end_on_fixture(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = run_cli(tmp_path, "tiny-asvs", *ALL)
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["config"] == {
        "search": "numpy",
        "model": "fake",
        "standard": "ASVS",
        "k_max": 10,
        "query_text": "section",
        "split": result["config"]["split"],
        "method": "dense",
    }
    assert result["config"]["split"]["part"] == "all"
    assert len(result["config"]["split"]["sha256"]) == 64
    assert result["metrics"]["n_cases"] == 3
    assert [c["case_id"] for c in result["cases"]] == ["ASVS:V2.2.1", "ASVS:V6.1.1", "ASVS:V7.1.1"]
    # Only 5 topics exist, so every case retrieves all 5 and recall@10 must be 1.
    assert all(len(c["retrieved"]) == 5 for c in result["cases"])
    assert result["metrics"]["recall@10"] == 1.0
    assert "recall@5" in capsys.readouterr().out


def test_cli_two_runs_give_identical_bytes(tmp_path: Path) -> None:
    first = run_cli(tmp_path / "one", "same", *ALL).read_bytes()
    second = run_cli(tmp_path / "two", "same", *ALL).read_bytes()
    assert first == second


def test_cli_limit_keeps_the_first_n_cases(tmp_path: Path) -> None:
    result = json.loads(
        run_cli(tmp_path, "limited", "--limit", "2", *ALL).read_text(encoding="utf-8")
    )
    assert [c["case_id"] for c in result["cases"]] == ["ASVS:V2.2.1", "ASVS:V6.1.1"]


def test_cli_fails_loudly_for_a_standard_without_cases(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                *("--standard", "No Such Standard", "--run-name", "x"),
                *("--backend", "numpy", "--embedder", "fake"),
                *("--data-dir", str(FIXTURE), "--results-dir", str(tmp_path)),
                *("--split", "all", "--splits-dir", str(FIXTURE / "splits")),
                *("--final-test-run", "--reason", "unit test"),
            ]
        )
    assert not (tmp_path / "x.json").exists()


def test_cli_runs_as_a_module(tmp_path: Path) -> None:
    # The documented way to run it: python -m scripts.run_eval from the repo root.
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_eval",
            *("--standard", "ASVS", "--run-name", "module-run"),
            *("--backend", "numpy", "--embedder", "fake"),
            *("--data-dir", str(FIXTURE), "--results-dir", str(tmp_path)),
            *("--split", "all", "--splits-dir", str(FIXTURE / "splits")),
            *("--final-test-run", "--reason", "unit test"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "n_cases" in completed.stdout
    assert (tmp_path / "module-run.json").exists()


def test_cli_test_half_is_locked_without_the_flag(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="locked"):
        run_cli(tmp_path, "peek", "--split", "test")


def test_cli_split_all_is_locked_too_and_logged(tmp_path: Path) -> None:
    """--split all contains the TEST half, so it needs the same flag and reason."""
    with pytest.raises(SystemExit, match="--split all reads it"):
        run_cli(tmp_path, "peek-all", "--split", "all")
    run_cli(tmp_path, "all-run", *ALL)
    log = (tmp_path / "test" / "test-runs.log").read_text(encoding="utf-8")
    assert "\tall-run\t" in log and "reason=unit test" in log


def test_cli_final_test_run_goes_to_results_test_and_is_logged(tmp_path: Path) -> None:
    path = run_cli(
        tmp_path, "weekly", "--split", "test", "--final-test-run", "--reason", "unit test"
    )
    result = json.loads(path.read_text(encoding="utf-8"))
    split = json.loads((FIXTURE / "splits" / "asvs.json").read_text(encoding="utf-8"))
    assert path.parent == tmp_path / "test"
    assert [c["case_id"] for c in result["cases"]] == split["test"]
    log = (tmp_path / "test" / "test-runs.log").read_text(encoding="utf-8")
    assert "\tweekly\t" in log and "reason=unit test" in log


def test_cli_a_test_run_is_never_scored_twice(tmp_path: Path) -> None:
    args = ("--split", "test", "--final-test-run", "--reason", "unit test")
    path = run_cli(tmp_path, "once", *args)
    before = path.read_bytes(), (tmp_path / "test" / "test-runs.log").read_bytes()
    with pytest.raises(SystemExit, match="already scored"):
        run_cli(tmp_path, "once", *args)
    assert (path.read_bytes(), (tmp_path / "test" / "test-runs.log").read_bytes()) == before


def test_cli_dev_split_scores_only_dev_cases(tmp_path: Path) -> None:
    path = run_cli(tmp_path, "dev-only", "--split", "dev")
    split = json.loads((FIXTURE / "splits" / "asvs.json").read_text(encoding="utf-8"))
    result = json.loads(path.read_text(encoding="utf-8"))
    assert [c["case_id"] for c in result["cases"]] == split["dev"]


def test_cli_test_run_needs_a_reason(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="reason"):
        run_cli(tmp_path, "no-reason", "--split", "test", "--final-test-run")


def test_cli_dev_runs_are_logged_as_trials(tmp_path: Path) -> None:
    run_cli(tmp_path, "trial-1", "--split", "dev")
    run_cli(tmp_path, "trial-2", "--split", "dev")
    run_cli(tmp_path, "not-a-trial", *ALL)
    lines = (tmp_path / "dev-trials.log").read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["run_name"] for x in lines] == ["trial-1", "trial-2"]
    assert json.loads(lines[0])["config"]["split"]["part"] == "dev"
