"""Step 4 scoring: letters back to topics, the threshold rows and report (no LLM, no DB)."""

import json
from pathlib import Path
from typing import Any

import pytest

from compliance_mapper import config
from compliance_mapper.llm_cache import write_cached
from scripts import make_ablation
from scripts.verify_candidates import judge_case, threshold_report, threshold_rows


def judged(verdict: str | None, confidence: float, is_gold: bool) -> tuple[dict[str, Any], bool]:
    """One case: its #1 judgement (None = malformed answer) and whether the #1 is gold."""
    top = None if verdict is None else {"cre_id": "x", "verdict": verdict, "confidence": confidence}
    return {"top": top}, is_gold


def test_threshold_rows_count_coverage_and_precision() -> None:
    cases = [
        judged("match", 0.95, True),
        judged("match", 0.65, False),
        judged("related", 0.75, True),  # any verdict: accepted on confidence alone
        judged(None, 0.0, True),  # malformed answer: never auto-accepted
        judged("no_match", 0.3, False),
    ]
    rows = {r["threshold"]: r for r in threshold_rows(cases)}
    assert rows[0.6]["accepted"] == 3 and rows[0.6]["sent_to_review"] == 2
    assert rows[0.6]["coverage"] == 0.6  # 3 accepted / ALL 5 cases (malformed included)
    assert rows[0.6]["precision"] == round(2 / 3, 6)
    assert rows[0.7]["accepted"] == 2 and rows[0.7]["precision"] == 1.0
    assert rows[0.9]["accepted"] == 1 and rows[0.9]["coverage"] == 0.2
    assert rows[0.5]["precision_ci"] is not None


def test_nothing_accepted_has_no_precision() -> None:
    rows = threshold_rows([judged("match", 0.4, True), judged(None, 0.0, False)])
    assert all(r["accepted"] == 0 and r["precision"] is None for r in rows)
    assert all(r["precision_ci"] is None and r["coverage"] == 0.0 for r in rows)


def test_report_keeps_its_keys_and_counts_malformed_answers() -> None:
    cases = [judged("match", 0.95, True)] * 3 + [judged(None, 0.0, True)]
    failures = [{"case_id": "X:3", "reason": "no parsed answer"}]
    tokens = {"input_tokens": 10, "output_tokens": 5}
    report = threshold_report(cases, failures, "gemini", "m", tokens)
    stable = {"n_cases", "rule", "precision_target", "grid", "chosen_threshold"}
    assert stable | {"verifier_failures", "tokens"} <= set(report)
    assert report["n_cases"] == 4 and report["malformed_answers"] == 1
    assert report["grid"][0]["coverage"] == 0.75  # 3 of ALL 4 cases
    assert "whatever its verdict" in report["rule"]
    assert "malformed answer is never accepted" in report["rule"]


def item_for(tmp_path: Path, answer: list[dict[str, Any]] | None) -> dict[str, Any]:
    """One work item with 3 retriever candidates (c1 c2 c3), the first 2 shown as A and B."""
    path = tmp_path / "answer.json"
    write_cached(
        path, {"parsed": None if answer is None else {"judgements": answer}, "parsing_error": None}
    )
    return {
        "path": path,
        "row": {"case_id": "X:1", "candidates": [["c1", 0.3], ["c2", 0.2], ["c3", 0.1]]},
        "all_ids": ["c1", "c2", "c3"],
        "shown_ids": ["c1", "c2"],
        "labels": {"A": "c1", "B": "c2"},
    }


def test_judge_case_turns_letters_back_into_topics(tmp_path: Path) -> None:
    answer = [
        {"label": "A", "verdict": "no_match", "confidence": 0.2},
        {"label": "B", "verdict": "related", "confidence": 0.6},
    ]
    result = judge_case(item_for(tmp_path, answer))
    assert result["ranked"] == [("c2", 0.6), ("c1", 0.2), ("c3", 0.0)]
    assert result["top"]["cre_id"] == "c2" and result["failure"] is None


@pytest.mark.parametrize(
    "answer",
    [
        None,  # nothing parsed
        [{"label": "A", "verdict": "match", "confidence": 0.9}],  # B not judged
        [
            {"label": "A", "verdict": "match", "confidence": 0.9},
            {"label": "c2", "verdict": "match", "confidence": 0.9},  # an id, not a letter
        ],
    ],
)
def test_malformed_answer_keeps_retriever_order_and_is_never_accepted(
    tmp_path: Path, answer: list[dict[str, Any]] | None
) -> None:
    result = judge_case(item_for(tmp_path, answer))
    assert result["ranked"] == [("c1", 0.3), ("c2", 0.2), ("c3", 0.1)]
    assert result["top"] is None and result["failure"]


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
