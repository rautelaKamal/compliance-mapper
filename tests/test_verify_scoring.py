"""Step 4 scoring: the threshold rows and how ABLATION.md shows them (no LLM, no DB)."""

import json
from pathlib import Path
from typing import Any

import pytest

from compliance_mapper import config
from scripts import make_ablation
from scripts.verify_candidates import threshold_rows


def judged(verdict: str | None, confidence: float, is_gold: bool) -> tuple[dict[str, Any], bool]:
    """One case: its #1 judgement (None = verifier failure) and whether the #1 is gold."""
    top = None if verdict is None else {"cre_id": "x", "verdict": verdict, "confidence": confidence}
    return {"top": top}, is_gold


def test_threshold_rows_count_coverage_and_precision() -> None:
    cases = [
        judged("match", 0.95, True),
        judged("match", 0.65, False),
        judged("related", 0.99, True),  # not a match: never auto-accepted
        judged(None, 0.0, True),  # verifier failure: never auto-accepted
    ]
    rows = {r["threshold"]: r for r in threshold_rows(cases)}
    assert rows[0.6]["accepted"] == 2 and rows[0.6]["sent_to_review"] == 2
    assert rows[0.6]["coverage"] == 0.5 and rows[0.6]["precision"] == 0.5
    assert rows[0.7]["accepted"] == 1 and rows[0.7]["precision"] == 1.0
    assert rows[0.5]["precision_ci"] is not None


def test_nothing_accepted_has_no_precision() -> None:
    rows = threshold_rows([judged("match", 0.4, True), judged("no_match", 0.9, False)])
    assert all(r["accepted"] == 0 and r["precision"] is None for r in rows)
    assert all(r["precision_ci"] is None and r["coverage"] == 0.0 for r in rows)


def test_ablation_says_when_no_threshold_reaches_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = {
        "rule": "lowest threshold ...",
        "precision_target": 0.7,
        "chosen_threshold": None,
        "n_cases": 2,
        "verifier_failures": [],
        "tokens": {"input_tokens": 10, "output_tokens": 5},
        "grid": [
            {
                "threshold": 0.5,
                "accepted": 1,
                "sent_to_review": 1,
                "coverage": 0.5,
                "precision": 1.0,
                "precision_ci": [0.6, 1.0],
            },
            {
                "threshold": 0.9,
                "accepted": 0,
                "sent_to_review": 2,
                "coverage": 0.0,
                "precision": None,
                "precision_ci": None,
            },
        ],
    }
    (tmp_path / make_ablation.THRESHOLD_FILE).write_text(json.dumps(report))
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    text = "\n".join(make_ablation.threshold_section())
    assert "No threshold reaches a precision CI lower bound of 0.7" in text
    assert "| 0.5 | 1 | 1 | 0.5000 | 1.0000 [0.600, 1.000] |" in text
    assert "— (nothing accepted)" in text
