"""Step 4 scoring: letters back to topics, the threshold rows and report (no LLM, no DB)."""

import json
from pathlib import Path
from typing import Any

import pytest

from compliance_mapper import config
from compliance_mapper.eval_cases import EvalCase
from compliance_mapper.llm_cache import write_cached
from compliance_mapper.runner import run_eval
from scripts import make_ablation, verify_candidates
from scripts.cache_candidates import STANDARDS
from scripts.rerank_candidates import lookup_search
from scripts.run_eval import K_MAX
from scripts.verify_candidates import (
    judge_case,
    position_scores,
    threshold_report,
    threshold_rows,
)

TOKENS = {"input_tokens": 10, "output_tokens": 5}


def judged(verdict: str | None, confidence: float, is_gold: bool) -> tuple[dict[str, Any], bool]:
    """One case: its #1 judgement (None = malformed answer) and whether the #1 is gold."""
    top = None if verdict is None else {"cre_id": "x", "verdict": verdict, "confidence": confidence}
    return {"top": top}, is_gold


def test_threshold_rows_count_coverage_and_precision() -> None:
    cases = [
        judged("match", 0.95, True),
        judged("match", 0.65, False),
        judged("related", 0.99, True),  # not a match: never auto-accepted, even if gold
        judged(None, 0.0, True),  # malformed answer: never auto-accepted
        judged("no_match", 0.95, False),  # a confident no-match: never auto-accepted
    ]
    rows = {r["threshold"]: r for r in threshold_rows(cases)}
    assert rows[0.6]["accepted"] == 2 and rows[0.6]["sent_to_review"] == 3
    assert rows[0.6]["coverage"] == 0.4  # 2 accepted / ALL 5 cases (malformed included)
    assert rows[0.6]["precision"] == 0.5
    assert rows[0.7]["accepted"] == 1 and rows[0.7]["precision"] == 1.0
    assert rows[0.9]["accepted"] == 1 and rows[0.9]["coverage"] == 0.2
    assert rows[0.5]["precision_ci"] is not None


def test_precision_ci_is_the_wilson_interval_of_the_accepted_cases() -> None:
    cases = [judged("match", 0.95, True), judged("match", 0.95, True), judged("match", 0.4, True)]
    row = threshold_rows(cases)[0]  # 0.5: 2 accepted, both correct
    assert row["precision"] == 1.0
    # Wilson 2/2: denominator 1 + 3.8416/2 = 2.9208; centre (1 + 0.9604) / 2.9208 = 0.671186;
    # half = 1.96 / 2.9208 * sqrt(3.8416 / 16) = 0.671049 * 0.49 = 0.328814 -> [0.342372, 1]
    assert row["precision_ci"] == [0.342372, 1.0]


def test_three_correct_of_three_accepted_cannot_choose_a_threshold() -> None:
    # 3 of 254 accepted, all correct: a percentile bootstrap would say [1.0, 1.0]
    cases = [judged("match", 0.95, True)] * 3 + [judged("match", 0.3, False)] * 251
    report = threshold_report(cases, [], "gemini", "m", TOKENS)
    for row in report["grid"]:
        assert row["accepted"] == 3 and row["precision"] == 1.0
        assert row["precision_ci"] == [0.438494, 1.0]
    assert report["chosen_threshold"] is None


def test_nothing_accepted_has_no_precision() -> None:
    rows = threshold_rows([judged("match", 0.4, True), judged(None, 0.0, False)])
    assert all(r["accepted"] == 0 and r["precision"] is None for r in rows)
    assert all(r["precision_ci"] is None and r["coverage"] == 0.0 for r in rows)


def test_report_keeps_its_keys_and_counts_malformed_answers() -> None:
    cases = [judged("match", 0.95, True)] * 3 + [judged(None, 0.0, True)]
    failures = [{"case_id": "X:3", "reason": "no parsed answer"}]
    report = threshold_report(cases, failures, "gemini", "m", TOKENS)
    stable = {"n_cases", "rule", "precision_target", "grid", "chosen_threshold"}
    assert stable | {"verifier_failures", "tokens"} <= set(report)
    assert report["n_cases"] == 4 and report["malformed_answers"] == 1
    assert report["grid"][0]["coverage"] == 0.75  # 3 of ALL 4 cases
    assert "verdict match AND confidence >= threshold" in report["rule"]
    assert "malformed answer is never accepted" in report["rule"]
    assert report["precision_ci_method"] == "wilson"
    assert "Wilson score interval" in report["rule"] and "bootstrap over" not in report["rule"]


def item_for(
    tmp_path: Path,
    answer: list[dict[str, Any]] | None,
    ids: tuple[str, ...] = ("c1", "c2", "c3"),
    n_shown: int = 2,
) -> dict[str, Any]:
    """One work item: retriever candidates `ids` in order, the first n_shown shown as A, B..."""
    path = tmp_path / "answer.json"
    write_cached(
        path, {"parsed": None if answer is None else {"judgements": answer}, "parsing_error": None}
    )
    shown = list(ids[:n_shown])
    return {
        "path": path,
        "row": {"case_id": "X:1", "candidates": [[c, 0.1] for c in ids]},
        "all_ids": list(ids),
        "shown_ids": shown,
        "labels": dict(zip("ABCDEFGHIJ", shown, strict=False)),
    }


def test_position_scores_strictly_decrease_along_the_order() -> None:
    assert position_scores(["b", "a", "c"]) == [("b", 1.0), ("a", 0.5), ("c", 1 / 3)]


def test_judge_case_turns_letters_back_into_topics(tmp_path: Path) -> None:
    answer = [
        {"label": "A", "verdict": "no_match", "confidence": 0.2},
        {"label": "B", "verdict": "related", "confidence": 0.6},
    ]
    result = judge_case(item_for(tmp_path, answer))
    # scores are position codes for the final order, not the confidences
    assert result["ranked"] == [("c2", 1.0), ("c1", 0.5), ("c3", 1 / 3)]
    assert result["top"]["cre_id"] == "c2" and result["failure"] is None
    assert result["top"]["confidence"] == 0.6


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
    assert result["ranked"] == [("c1", 1.0), ("c2", 0.5), ("c3", 1 / 3)]
    assert result["top"] is None and result["failure"]


def j(label: str, verdict: str, confidence: float) -> dict[str, Any]:
    """One judgement as the cache stores it."""
    return {"label": label, "verdict": verdict, "confidence": confidence}


@pytest.mark.parametrize(
    ("ids", "answer", "expected"),
    [
        # (a) a "related" topic with a higher confidence than the "match": match goes first
        (
            ("c1", "c2", "c3"),
            [j("A", "related", 0.9), j("B", "match", 0.4), j("C", "no_match", 0.1)],
            ["c2", "c1", "c3"],
        ),
        # (b) a tie on verdict and confidence: the retriever's order wins, not the cre_id
        (
            ("z9", "a1", "m5"),
            [j("A", "match", 0.8), j("B", "match", 0.8), j("C", "no_match", 0.2)],
            ["z9", "a1", "m5"],
        ),
        # a malformed answer: the retriever's order, even where cre_id would sort otherwise
        (("z9", "a1", "m5"), None, ["z9", "a1", "m5"]),
    ],
)
def test_result_file_order_equals_judge_case_order(
    tmp_path: Path,
    ids: tuple[str, ...],
    answer: list[dict[str, Any]] | None,
    expected: list[str],
) -> None:
    judgedcase = judge_case(item_for(tmp_path, answer, ids, n_shown=3))
    case = EvalCase("X:1", "X", "1", "the query", ["gold"])
    search = lookup_search({"the query": judgedcase["ranked"]})
    result = run_eval([case], search, "X", K_MAX, "order-test", {})
    written = [cre_id for cre_id, _ in result["cases"][0]["retrieved"]]
    assert [cre_id for cre_id, _ in judgedcase["ranked"]] == expected
    assert written == expected  # the runner's re-sort keeps judge_case's order


def scoring_items(tmp_path: Path) -> list[dict[str, Any]]:
    """One fake DEV case per standard, each with a well-formed cached answer (no real data)."""
    items = []
    for i, standard in enumerate(STANDARDS):
        path = tmp_path / "cache" / f"{i}.json"
        answer = {"judgements": [j("A", "no_match", 0.1), j("B", "match", 0.9)]}
        usage = {"input_tokens": 10, "output_tokens": 2, "output_token_details": {"reasoning": 1}}
        write_cached(path, {"parsed": answer, "parsing_error": None, "usage": usage})
        items.append(
            {
                "standard": standard,
                "row": {
                    "case_id": f"{standard}:S-{i}",
                    "query_text": f"query {i}",
                    "gold_cre_ids": ["c2"],
                    "candidates": [["c1", 0.3], ["c2", 0.2]],
                },
                "all_ids": ["c1", "c2"],
                "shown_ids": ["c1", "c2"],
                "labels": {"A": "c1", "B": "c2"},
                "prompt": f"prompt {i}",
                "path": path,
            }
        )
    return items


@pytest.fixture
def results_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary results/ folder; the split description is faked (no splits/ read)."""
    out = tmp_path / "results"
    monkeypatch.setattr(config, "RESULTS_DIR", out)
    monkeypatch.setattr(
        verify_candidates, "split_info", lambda standard, part="dev": {"part": part}
    )
    return out


def test_score_and_write_writes_everything_once_and_never_again(
    tmp_path: Path, results_dir: Path
) -> None:
    items = scoring_items(tmp_path)
    verify_candidates.score_and_write(items, "gemini", "m")
    written = sorted(p.name for p in results_dir.iterdir())
    expected = sorted([*(p.name for p in verify_candidates.output_files("m")), "dev-trials.log"])
    assert written == expected
    log = (results_dir / "dev-trials.log").read_text().splitlines()
    assert len(log) == 3
    result = json.loads(
        (results_dir / f"{verify_candidates.run_name('m', 'CWE')}.json").read_text()
    )
    assert result["cases"][0]["retrieved"] == [["c2", 1.0], ["c1", 0.5]]
    report = json.loads(verify_candidates.threshold_file("m").read_text())
    assert report["precision_ci_method"] == "wilson" and report["n_cases"] == 3
    assert report["tokens"] == {"input_tokens": 30, "output_tokens": 6, "thinking_tokens": 3}

    before = {p.name: p.read_bytes() for p in results_dir.iterdir()}
    with pytest.raises(SystemExit, match="already scored.*delete these files deliberately"):
        verify_candidates.score_and_write(items, "gemini", "m")
    assert {p.name: p.read_bytes() for p in results_dir.iterdir()} == before  # no new line


def test_score_and_write_refuses_if_only_the_threshold_file_exists(
    tmp_path: Path, results_dir: Path
) -> None:
    results_dir.mkdir()
    verify_candidates.threshold_file("m").write_text("{}")
    with pytest.raises(SystemExit, match="_threshold.json"):
        verify_candidates.score_and_write(scoring_items(tmp_path), "gemini", "m")
    assert sorted(p.name for p in results_dir.iterdir()) == [
        verify_candidates.threshold_file("m").name
    ]


def test_score_and_write_writes_nothing_if_a_late_case_cannot_be_scored(
    tmp_path: Path, results_dir: Path
) -> None:
    items = scoring_items(tmp_path)
    items[-1]["path"].unlink()  # the last standard's case has no answer
    with pytest.raises(SystemExit, match="has no cached answer"):
        verify_candidates.score_and_write(items, "gemini", "m")
    assert not results_dir.exists()  # not even the first standard's result or log line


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


# ---- step 5 ("abstain", prompt v4) ----


def abstain_items(tmp_path: Path, none_fits: list[bool]) -> list[dict[str, Any]]:
    """scoring_items with a none_fit answer per case (case i gets none_fits[i])."""
    items = scoring_items(tmp_path)
    for item, none_fit in zip(items, none_fits, strict=True):
        record = json.loads(item["path"].read_text())
        record["parsed"]["none_fit"] = none_fit
        write_cached(item["path"], record)
    return items


def test_step_5_writes_its_own_files_and_the_none_fit_table(
    tmp_path: Path, results_dir: Path
) -> None:
    step5 = verify_candidates.STEP5
    items = abstain_items(tmp_path, [False, True, False])
    verify_candidates.score_and_write(items, "gemini", "m", step5)
    written = sorted(p.name for p in results_dir.iterdir())
    assert written == sorted(
        [*(p.name for p in verify_candidates.output_files("m", step5)), "dev-trials.log"]
    )
    results = [name for name in written if name != "dev-trials.log"]
    assert results and all(name.startswith("w2_dev_s5_abstain-m_") for name in results)
    result = json.loads(
        (results_dir / f"{verify_candidates.run_name('m', 'CWE', step5)}.json").read_text()
    )
    assert result["config"]["prompt_version"] == "v4"
    assert result["config"]["method"] == "hybrid+llm-verifier+abstain"
    assert result["cases"][0]["retrieved"] == [["c2", 1.0], ["c1", 0.5]]  # step 4's order
    report = json.loads(verify_candidates.threshold_file("m", step5).read_text())
    assert report["step"] == "step 5" and report["rule"].startswith(
        "auto-accept = none_fit is false"
    )
    # every case's gold (c2) was shown; the second case said none_fit: not accepted
    assert report["grid"][0]["accepted"] == 2
    table = report["none_fit"]
    assert table["gold_in_top10"]["cases"] == 3 and table["gold_in_top10"]["none_fit_true"] == 1
    assert table["gold_not_in_top10"] == {
        "cases": 0, "none_fit_true": 0, "share": None, "share_ci": None,
    }  # fmt: skip
    assert table["none_fit_true_but_top1_match"] == 1  # its #1 is still a "match"


def test_step_4_report_has_no_none_fit_table() -> None:
    report = threshold_report([judged("match", 0.95, True)], [], "gemini", "m", TOKENS)
    assert "none_fit" not in report and report["step"] == "step 4"


def test_threshold_rows_drop_a_none_fit_case() -> None:
    top = {"cre_id": "x", "verdict": "match", "confidence": 0.95}
    cases = [({"top": top, "none_fit": True}, True), ({"top": top, "none_fit": False}, True)]
    assert threshold_rows(cases)[0]["accepted"] == 1


def test_ablation_shows_step_5_with_its_none_fit_table(tmp_path: Path, results_dir: Path) -> None:
    step5 = verify_candidates.STEP5
    verify_candidates.score_and_write(
        abstain_items(tmp_path, [True, False, False]), "g", "m", step5
    )
    name = verify_candidates.threshold_file("m", step5).name
    (results_dir / make_ablation.THRESHOLD_FILES["step 5"]).write_text(
        (results_dir / name).read_text()
    )
    text = "\n".join(make_ablation.threshold_section("step 5"))
    assert "## Step 5: confidence threshold (combined DEV)" in text
    assert "auto-accepted** if `none_fit` is false AND its verdict" in text
    assert "| a gold topic among the 10 candidates | 0.3333 [" in text and "(1/3) |" in text
    assert "| no gold topic among the 10 candidates | — (no cases) |" in text
    assert make_ablation.threshold_section("step 4") == []  # not written in this test


# --- The final TEST run (owner, 2026-12-05): step 5 only, results/test/, scored once ----


def write_dev_threshold(chosen: float | None) -> None:
    """Step 5's DEV threshold table, which a TEST scoring quotes (it never chooses again)."""
    path = verify_candidates.threshold_file("m", verify_candidates.STEP5, "dev")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"chosen_threshold": chosen}))


def test_test_scoring_writes_to_results_test_and_logs_there(
    tmp_path: Path, results_dir: Path
) -> None:
    write_dev_threshold(0.8)
    step5 = verify_candidates.STEP5
    verify_candidates.score_and_write(scoring_items(tmp_path), "gemini", "m", step5, "test", "why")
    test_dir = results_dir / "test"
    outputs = [p.name for p in verify_candidates.output_files("m", step5, "test")]
    assert sorted(p.name for p in test_dir.iterdir()) == sorted([*outputs, "test-runs.log"])
    assert all(name.startswith("w2_test_s5_abstain-m_") for name in outputs)
    log = (test_dir / "test-runs.log").read_text().splitlines()
    assert len(log) == 3 and all(line.endswith("\treason=why") for line in log)
    assert not (results_dir / "dev-trials.log").exists()  # TEST runs are not DEV trials
    name = verify_candidates.run_name("m", "CWE", step5, "test")
    assert json.loads((test_dir / f"{name}.json").read_text())["config"]["split"]["part"] == "test"
    report = json.loads(verify_candidates.threshold_file("m", step5, "test").read_text())
    assert report["set"] == "combined TEST" and report["threshold_chosen_on"] == "combined DEV"
    # 3 correct of 3 has a Wilson lower bound far below 0.7, so choosing on TEST would give
    # None: 0.8 can only be the DEV choice, copied unchanged.
    assert report["chosen_threshold"] == 0.8
    assert "never chosen on TEST" in report["rule"] and "3 TEST cases" in report["rule"]


def test_test_scoring_needs_the_dev_table_and_is_never_written_twice(
    tmp_path: Path, results_dir: Path
) -> None:
    step5, items = verify_candidates.STEP5, scoring_items(tmp_path)
    with pytest.raises(SystemExit, match="no DEV threshold table"):
        verify_candidates.score_and_write(items, "gemini", "m", step5, "test", "why")
    assert not (results_dir / "test").exists()
    write_dev_threshold(None)
    verify_candidates.score_and_write(items, "gemini", "m", step5, "test", "why")
    before = {p.name: p.read_bytes() for p in (results_dir / "test").iterdir()}
    with pytest.raises(SystemExit, match="already scored on TEST"):
        verify_candidates.score_and_write(items, "gemini", "m", step5, "test", "why")
    assert {p.name: p.read_bytes() for p in (results_dir / "test").iterdir()} == before


def test_step_4_has_no_test_names_and_dev_names_are_unchanged() -> None:
    with pytest.raises(SystemExit, match="not run on TEST"):
        verify_candidates.run_name("m", "CWE", verify_candidates.STEP4, "test")
    assert verify_candidates.run_name("m", "CWE", verify_candidates.STEP5) == (
        "w2_dev_s5_abstain-m_cwe"
    )
    assert verify_candidates.threshold_file("m").parent == config.RESULTS_DIR


def test_step_6b_reads_the_fine_tuned_candidates_with_its_declared_names() -> None:
    from scripts.compare_steps import runs_of
    from scripts.make_ablation import THRESHOLD_FILES

    step6 = verify_candidates.VERIFIER_STEPS[6]
    assert step6.prompt_version == verify_candidates.STEP5.prompt_version  # step 5's prompt
    assert verify_candidates.candidates_folder(step6, "dev").name == "step6-seed1"
    assert verify_candidates.candidates_folder(verify_candidates.STEP5, "dev").name == "step1b"
    model = "openai/gpt-oss-120b"
    assert verify_candidates.threshold_file(model, step6).name == THRESHOLD_FILES["step 6"]
    names = {verify_candidates.run_name(model, s, step6) for s in STANDARDS}
    assert names == set(runs_of("step 6").values())
    with pytest.raises(SystemExit, match="not run on TEST"):
        verify_candidates.run_name(model, "CWE", step6, "test")


def test_step_6b_records_the_fine_tuned_model_not_the_base_one(results_dir: Path) -> None:
    step6 = verify_candidates.VERIFIER_STEPS[6]
    items = [{"prompt": "p"}]
    cfg = verify_candidates.run_config_for(items, "CWE", "groq", "m", 0, step6)
    assert cfg["model"] == "step6-seed1"
    assert cfg["embed_weights_sha256"].startswith("9e65ee6d")
    assert cfg["candidates_sha256"].startswith("ed93fea8")  # cwe.jsonl, as pinned
    base = verify_candidates.run_config_for(items, "CWE", "groq", "m", 0, verify_candidates.STEP5)
    assert base["model"] == config.embed_model_name() and "candidates_sha256" not in base


def test_pinned_inputs_must_match_their_hashes_and_meta(tmp_path: Path) -> None:
    import hashlib
    from dataclasses import replace

    (tmp_path / "cwe.jsonl").write_text("{}\n")
    digest = hashlib.sha256(b"{}\n").hexdigest()
    meta = {"model": "m1", "split": "dev", "weights_sha256": {"model.safetensors": "w1"}}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    step = replace(
        verify_candidates.STEP5,
        embed_model="m1",
        embed_weights_sha256="w1",
        candidates_sha256=(("cwe.jsonl", digest),),
    )
    assert verify_candidates.pinned_input_problems(step, tmp_path) == []
    (tmp_path / "cwe.jsonl").write_text("{} \n")  # re-cached: another order or score
    assert verify_candidates.pinned_input_problems(step, tmp_path) == [
        "cwe.jsonl is missing or differs from the pinned SHA-256"
    ]
    assert verify_candidates.pinned_input_problems(verify_candidates.STEP5, tmp_path) == []


def test_step_6b_is_refused_on_test_before_any_folder_is_read() -> None:
    with pytest.raises(SystemExit, match="no TEST candidates of step6-seed1"):
        verify_candidates.candidates_folder(verify_candidates.VERIFIER_STEPS[6], "test")
    assert verify_candidates.candidates_folder(verify_candidates.STEP5, "test").name == (
        "step1b-test"
    )
