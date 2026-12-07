"""Tests for the step-4 diagnosis (scripts.diagnose_verifier) and the README table."""

from typing import Any

import pytest

from scripts.diagnose_verifier import (
    bucket_of,
    calibration,
    match_judgements,
    restricted_rows,
    split_wrong,
    top_match_judgements,
    verdict_table,
)
from scripts.make_readme_week2 import auto_accept_line, cell, update_readme


def row(gold: set[str], shown: bool, top: tuple[str, str, float]) -> dict[str, Any]:
    """A case row: gold set, gold in top 10 or not, and its #1 (cre_id, verdict, conf)."""
    cre_id, verdict, confidence = top
    judgement = {"cre_id": cre_id, "verdict": verdict, "confidence": confidence}
    return {"case_id": cre_id, "gold": gold, "gold_in_top10": shown, "top": judgement,
            "judgements": [judgement]}  # fmt: skip


ROWS = [
    row({"a"}, True, ("a", "match", 0.95)),  # accepted at 0.5 and 0.9, correct
    row({"a"}, True, ("b", "match", 0.95)),  # accepted at both, wrong, gold shown
    row({"a"}, False, ("c", "match", 0.95)),  # accepted at both, wrong, gold not shown
    row({"a"}, False, ("d", "match", 0.6)),  # accepted at 0.5 only, wrong, not shown
    row({"a"}, True, ("a", "related", 0.9)),  # never accepted (not a match)
]


def test_split_wrong_separates_gold_shown_from_not_shown() -> None:
    assert split_wrong(ROWS, 0.5) == {
        "accepted": 4,
        "correct": 1,
        "wrong": 3,
        "wrong_gold_shown": 1,
        "wrong_gold_not_shown": 2,
    }
    assert split_wrong(ROWS, 0.9)["wrong_gold_not_shown"] == 1


def test_restricted_rows_only_count_cases_whose_gold_was_shown() -> None:
    at_05 = restricted_rows(ROWS)[0]
    assert at_05["threshold"] == 0.5
    assert (at_05["n"], at_05["accepted"], at_05["correct"]) == (3, 2, 1)


def test_restricted_rows_have_no_lower_bound_when_nothing_is_accepted() -> None:
    rows = [row({"a"}, True, ("a", "no_match", 0.99))]
    assert all(r["low"] is None for r in restricted_rows(rows))


@pytest.mark.parametrize(
    ("confidence", "bucket"),
    [(0.0, (0.0, 0.5)), (0.5, (0.5, 0.6)), (0.89, (0.8, 0.9)), (0.9, (0.9, 1.0)),
     (1.0, (0.9, 1.0))],
)  # fmt: skip
def test_bucket_of_puts_one_in_the_last_bucket(
    confidence: float, bucket: tuple[float, float]
) -> None:
    assert bucket_of(confidence) == bucket


def test_calibration_counts_hits_per_bucket_and_skips_empty_ones() -> None:
    table = calibration([(0.95, True), (0.91, False), (0.85, False)])
    assert [(b["bucket"], b["n"], b["hits"]) for b in table] == [
        ("[0.8, 0.9)", 1, 0),
        ("[0.9, 1.0]", 2, 1),
    ]
    assert table[1]["mean_conf"] == pytest.approx(0.93)


def test_match_judgements_skip_other_verdicts() -> None:
    assert match_judgements(ROWS) == [(0.95, True), (0.95, False), (0.95, False), (0.6, False)]
    assert top_match_judgements(ROWS) == match_judgements(ROWS)


def test_verdict_table_counts_gold_per_verdict() -> None:
    assert verdict_table(ROWS) == [("match", 4, 1), ("related", 1, 1), ("no_match", 0, 0)]


REPORT = {
    "chosen_threshold": None,
    "precision_target": 0.7,
    "n_cases": 254,
    "grid": [
        {"threshold": 0.5, "precision": 0.45, "precision_ci": [0.38, 0.52], "coverage": 0.74,
         "accepted": 189},
        {"threshold": 0.9, "precision": 0.5625, "precision_ci": [0.476, 0.645],
         "coverage": 0.504, "accepted": 128},
    ],
}  # fmt: skip


def test_auto_accept_line_says_not_reached_and_quotes_the_best_row() -> None:
    line = auto_accept_line(REPORT)
    assert line.startswith("**Auto-accept is not reached:**")
    assert "threshold 0.9, precision 0.562 [0.476, 0.645]" in line
    assert "(128 of 254 cases)" in line


def test_auto_accept_line_names_a_chosen_threshold() -> None:
    assert auto_accept_line({**REPORT, "chosen_threshold": 0.9}).startswith(
        "**Auto-accept threshold: 0.9.**"
    )


def test_cell_formats_value_and_ci() -> None:
    result = {"metrics": {"mrr": 0.40523}, "metrics_ci": {"mrr": [0.3471, 0.4634]}}
    assert cell(result, "mrr") == "0.4052 [0.347, 0.463]"


def test_the_adopted_llm_step_is_in_the_table_and_has_a_threshold_file() -> None:
    from scripts.make_ablation import THRESHOLD_FILES
    from scripts.make_readme_week2 import ADOPTED_LLM_STEP, STEPS

    assert ADOPTED_LLM_STEP in [label for label, _change in STEPS]
    assert ADOPTED_LLM_STEP in THRESHOLD_FILES


def test_update_readme_replaces_only_the_marked_block(tmp_path: Any) -> None:
    from scripts.make_readme_week2 import README_END, README_START

    path = tmp_path / "README.md"
    path.write_text(f"before\n{README_START}\nold\n{README_END}\nafter\n", encoding="utf-8")
    update_readme(path, f"{README_START}\nnew\n{README_END}")
    assert path.read_text(encoding="utf-8") == f"before\n{README_START}\nnew\n{README_END}\nafter\n"


def test_step5_plain_lines_state_catch_rate_cost_and_bottleneck() -> None:
    from scripts.make_ablation import step5_plain_lines

    numbers = {
        "caught": {"share": 0.3817, "none_fit_true": 50, "cases": 131},
        "false_alarms": {"share": 0.0569, "none_fit_true": 7, "cases": 123},
        "chosen_threshold": None,
        "precision_target": 0.7,
        "recall1_combined": {"diff": -0.0184, "low": -0.041, "high": 0.004},
        "recall1_pool": {"diff": -0.0353, "low": -0.074, "high": -0.005},
        "recall10": 0.4519,
    }
    text = "\n".join(step5_plain_lines(numbers))
    assert "38% (50/131)" in text and "6% (7/123): false alarms" in text
    assert "**Auto-accept: still not reached.**" in text
    assert "-0.035 [-0.074, -0.005] (clearly worse) on the ISO 27001 + CWE pool" in text
    assert "-0.018 [-0.041, +0.004] (no clear difference) on combined DEV" in text
    assert "recall@10 on combined DEV is 0.4519" in text and "future work" in text


def test_step6_plain_lines_state_gain_source_recall1_none_fit_and_auto_accept() -> None:
    from scripts.make_ablation import step6_plain_lines

    numbers = {
        "recall5": {
            "combined": {"diff": 0.0588, "low": 0.025, "high": 0.097},
            "nist": {"diff": 0.0733, "low": 0.020, "high": 0.133},
            "pool": {"diff": 0.0379, "low": 0.011, "high": 0.071},
        },
        "recall1": {
            "combined": {"diff": 0.034, "low": 0.003, "high": 0.063},
            "nist": {"diff": 0.04, "low": -0.007, "high": 0.087},
            "pool": {"diff": -0.02, "low": -0.05, "high": -0.001},
        },
        "recall10": {"diff": 0.0871, "low": 0.051, "high": 0.128},
        "recall10_step5": 0.4519,
        "recall10_step6": 0.5390,
        "caught": {"share": 0.3796, "none_fit_true": 41, "cases": 108},
        "false_alarms": {"share": 0.1164, "none_fit_true": 17, "cases": 146},
        "chosen_threshold": None,
        "precision_target": 0.7,
    }
    text = "\n".join(step6_plain_lines(numbers))
    assert "+0.059 [+0.025, +0.097] (improvement) on combined DEV" in text
    assert "+0.073 [+0.020, +0.133] (improvement) on NIST dev" in text
    assert "rose from 0.4519 (step 5's candidates) to 0.5390, +0.087 [+0.051, +0.128]" in text
    assert "+0.040 [-0.007, +0.087] (no clear difference) on NIST dev" in text
    assert "-0.020 [-0.050, -0.001] (clearly worse) on the ISO 27001 + CWE pool" in text
    assert "38% (41/108)" in text and "12% (17/146): false alarms" in text
    assert "**Auto-accept: still not reached.**" in text
