"""The final TEST report (scripts/make_test_report.py) on small made-up result files.

No real result is read: every DEV and TEST run below is built with the real runner from a
fixed ranking, so the report's tables, verdicts and README block can be checked without
any TEST number existing.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from compliance_mapper import config
from compliance_mapper.eval_cases import EvalCase
from compliance_mapper.runner import run_eval
from scripts import make_test_report
from scripts.compare_steps import runs_of
from scripts.make_ablation import CWE, ISO, NIST
from scripts.rerank_candidates import lookup_search
from scripts.run_eval import K_MAX
from scripts.verify_candidates import STEP6B, threshold_file

FILLER = [f"x{j}" for j in range(10)]  # never gold


def fake_result(name: str, standard: str, part: str, hit: bool) -> dict[str, Any]:
    """Four cases of one standard; each gold topic is ranked #1 if hit, else not in the top 10."""
    cases = [
        EvalCase(f"{standard}:S-{i}", standard, f"S-{i}", f"query {i}", [f"g{i}"]) for i in range(4)
    ]
    rankings = {
        c.query_text: [(f"g{i}" if hit else "x", 1.0), *((x, 0.5) for x in FILLER)]
        for i, c in enumerate(cases)
    }
    run_config = {"split": {"part": part}, "method": "fake"}
    return run_eval(cases, lookup_search(rankings), standard, K_MAX, name, run_config)


def write(path: Path, result: dict[str, Any]) -> None:
    """Write one result file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result), encoding="utf-8")


def threshold_report(chosen: float | None) -> dict[str, Any]:
    """A step-5 TEST threshold file in the shape verify_candidates writes."""
    group = {"cases": 6, "none_fit_true": 1, "share": 0.166667, "share_ci": [0.03, 0.56]}
    return {
        "rule": "auto-accept = none_fit is false AND ...",
        "precision_target": 0.7,
        "chosen_threshold": chosen,
        "n_cases": 12,
        "malformed_answers": 0,
        "tokens": {"input_tokens": 100, "output_tokens": 50, "thinking_tokens": 20},
        "grid": [
            {
                "threshold": 0.5,
                "accepted": 6,
                "sent_to_review": 6,
                "coverage": 0.5,
                "precision": 0.5,
                "precision_ci": [0.19, 0.81],
            },
            {
                "threshold": 0.9,
                "accepted": 0,
                "sent_to_review": 12,
                "coverage": 0.0,
                "precision": None,
                "precision_ci": None,
            },
        ],
        "none_fit": {
            "gold_in_top10": group,
            "gold_not_in_top10": group,
            "none_fit_true_but_top1_match": 0,
            "malformed_left_out": 0,
        },
    }


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary repo: DEV results where step 6 beats the baseline, TEST where it does not.

    On DEV the baseline and step 1b miss every case and step 6 (step 6b's runs) hits every
    one; on TEST every step misses every case. So "step 6 vs baseline" is an improvement
    on DEV and not on TEST, which the DEV-next-to-TEST table must say.
    """
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "DOCS_DIR", tmp_path / "docs")
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(make_test_report, "read_topics", lambda path: [])  # no topic tree
    for label, _change, test_runs in make_test_report.TEST_STEPS:
        for standard in (NIST, ISO, CWE):
            dev_name = runs_of(label)[standard]
            write(
                tmp_path / "results" / f"{dev_name}.json",
                fake_result(dev_name, standard, "dev", hit=label == "step 6"),
            )
            test_name = test_runs[standard]
            write(
                tmp_path / "results" / "test" / f"{test_name}.json",
                fake_result(test_name, standard, "test", hit=False),
            )
    threshold = threshold_file(make_test_report.MODEL, STEP6B, "test")
    write(threshold, threshold_report(None))
    week1 = make_test_report.WEEK1_NIST
    write(tmp_path / "results" / f"{week1}.json", fake_result(week1, NIST, "all", hit=False))
    log = tmp_path / "results" / "test" / "test-runs.log"
    log.write_text(
        "2026-12-06T01:00:00+00:00\tw2_test_baseline_cwe\trecall@5=0\treason=r\n"
        "2026-12-08T01:00:00+00:00\tw2_test_s6b\trecall@5=0\treason=r\n"
    )
    (tmp_path / "docs").mkdir()
    readme = tmp_path / "README.md"
    readme.write_text(
        f"top\n{make_test_report.README_START}\nnot scored yet\n"
        f"{make_test_report.README_END}\nbottom\n"
    )
    return tmp_path


def test_main_writes_the_report_and_only_the_readme_test_block(repo: Path) -> None:
    assert make_test_report.main() == 0
    text = (repo / "docs" / "TEST-RESULTS.md").read_text()
    assert (
        "recall@5 on the NIST TEST half, step 6 (step 6b, the final configuration) = 0.0000" in text
    )
    assert "on 2026-12-06 to 2026-12-08 UTC (2 lines)" in text
    assert "### NIST TEST (n=4)" in text and "### combined TEST (n=12)" in text
    assert "### ISO 27001 TEST (n=4)" in text and "### CWE TEST (n=4)" in text
    assert "## Diagnostics (never the headline)" in text
    assert "## Secondary: hierarchy-aware recall@5 (never the headline)" in text
    assert "| step 6 vs baseline | +0.0000 [+0.000, +0.000] no clear difference |" in text
    assert "of the 4 NIST TEST cases, 4 have the same top 10 as in the week-1 run" in text
    assert "Run log of `docs/TEST-RUN.md`" in text and "nothing was changed" not in text
    assert "### step 6 vs baseline (B - A)" in text
    # step 6 vs baseline: an improvement on DEV, not on TEST, and the table says so
    assert "| step 6 vs baseline | improvement | no clear difference | **no** |" in text
    assert "## Step 6b: auto-accept on combined TEST" in text
    assert "the step 1b vs step 6 difference is their joint effect" in text
    assert "(step 6 vs step 5) is not repeated on TEST" in text
    assert "| step 1b vs baseline | no clear difference | no clear difference | yes |" in text
    assert "**No threshold was chosen on DEV**" in text
    assert "| no gold topic among the 10 candidates |" in text  # the none_fit table
    readme = (repo / "README.md").read_text()
    assert readme.startswith("top\n") and readme.endswith("bottom\n")
    assert "not scored yet" not in readme and "docs/TEST-RESULTS.md" in readme
    assert "Auto-accept stays off" in readme


def test_a_dev_result_is_never_read_as_a_test_result(repo: Path) -> None:
    name = make_test_report.TEST_STEPS[0][2][CWE]
    write(repo / "results" / "test" / f"{name}.json", fake_result(name, CWE, "dev", hit=False))
    with pytest.raises(SystemExit, match="is not a TEST run"):
        make_test_report.load_test(name)


def test_a_threshold_chosen_on_dev_is_quoted_with_its_test_row() -> None:
    lines = make_test_report.auto_accept_lines(threshold_report(0.5))
    assert any(
        "**Threshold chosen on DEV: 0.5.** On TEST it auto-accepts 6 of 12" in line
        for line in lines
    )


def test_test_run_names_match_the_documented_commands() -> None:
    """Every TEST run name the report reads appears in docs/TEST-RUN.md (declared plan)."""
    plan = (Path(__file__).parent.parent / "docs" / "TEST-RUN.md").read_text()
    for _label, _change, runs in make_test_report.TEST_STEPS:
        for name in runs.values():
            assert name in plan, name


def test_ranking_differences_counts_shared_cases_with_another_top_10() -> None:
    a = fake_result("a", CWE, "test", hit=True)
    b = fake_result("b", CWE, "test", hit=False)
    assert make_test_report.ranking_differences(a, a) == (4, 0)
    assert make_test_report.ranking_differences(a, b) == (4, 4)


def test_hierarchy_recall_counts_a_direct_parent_and_is_never_below_strict() -> None:
    result = fake_result("h", CWE, "test", hit=False)  # top 1 is "x", never a gold topic
    neighbours = {"g0": {"x"}, "x": {"g0"}}  # "x" is g0's direct parent or child
    values = make_test_report.hierarchy_by_case(result, neighbours)
    assert values[f"{CWE}:S-0"] == 1.0 and values[f"{CWE}:S-1"] == 0.0


def test_the_final_step_is_step_6b_in_step_5s_place() -> None:
    labels = [label for label, _change, _runs in make_test_report.TEST_STEPS]
    assert labels == ["baseline", "step 1b", "step 6"]  # no step 4, no step 5 (owner)
    final = dict((label, runs) for label, _change, runs in make_test_report.TEST_STEPS)["step 6"]
    assert all(name.startswith("w2_test_s6b_finetuned-abstain-") for name in final.values())
    assert make_test_report.FINAL_VERIFIER.label == make_test_report.FINAL_STEP
