"""scripts.compare_step6: the step-6 DEV report and gate, on made-up candidate files.

No model, no database, nothing from data/processed: every test writes its own tiny
candidate folders, split files and topic tree in tmp_path. Each case has one gold topic,
t00, whose parent in the topic tree is t01. A "rank" below is where t00 sits in the
cached list of 50 candidates; t01 always sits in the best free place before or after it.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from compliance_mapper.pooling import pool_results
from scripts import compare_step6
from scripts.compare_step6 import (
    GATE_FAILED,
    GATE_PASSED,
    main,
    mean_ci,
    paired_diff,
    score_sets,
)

NIST, ISO, CWE = "NIST 800-53 v5", "ISO 27001", "CWE"
DEV = {
    NIST: ["NIST 800-53 v5:AC-1", "NIST 800-53 v5:AC-2", "NIST 800-53 v5:AU-2"],
    ISO: ["ISO 27001:5.1", "ISO 27001:5.2"],
    CWE: ["CWE:1", "CWE:2", "CWE:3"],
}
TEST = {NIST: ["NIST 800-53 v5:AC-9"], ISO: ["ISO 27001:5.9"], CWE: ["CWE:9"]}
SLUGS = {NIST: "nist-800-53-v5", ISO: "iso-27001", CWE: "cwe"}
ALL_DEV = [c for ids in DEV.values() for c in ids]


def ranking(gold_rank: int) -> list[list[Any]]:
    """50 candidates with the gold topic t00 at gold_rank (1-based), RRF-like scores."""
    others = [f"t{i:02d}" for i in range(1, 50)]
    ids = others[: gold_rank - 1] + ["t00"] + others[gold_rank - 1 :]
    return [[cre_id, round(1 / (60 + r), 6)] for r, cre_id in enumerate(ids, start=1)]


def row(case_id: str, gold_rank: int, n_candidates: int = 50) -> dict[str, Any]:
    """One cached candidate row in scripts.cache_candidates' format."""
    standard = case_id.split(":", 1)[0]
    return {
        "case_id": case_id,
        "standard": standard,
        "query_text": "made-up query",
        "gold_cre_ids": ["t00"],
        "candidates": ranking(gold_rank)[:n_candidates],
    }


def write_run(folder: Path, ranks: dict[str, int], meta: dict[str, Any] | None) -> None:
    """Write one model's three candidate files (and its meta.json unless meta is None)."""
    folder.mkdir(parents=True)
    for standard, slug in SLUGS.items():
        rows = [row(c, ranks[c]) for c in sorted(ranks) if c.startswith(f"{standard}:")]
        (folder / f"{slug}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if meta is not None:
        (folder / "meta.json").write_text(json.dumps(meta))


def seed_meta(name: str, **changes: Any) -> dict[str, Any]:
    """The meta.json scripts.cache_candidates writes for a fine-tuned model."""
    meta = {
        "depth": 50,
        "rrf_k": 60,
        "model": name,
        "split": "dev",
        "weights_sha256": {"model.safetensors": "ab" * 32},
    }
    return meta | changes


def setup_inputs(tmp_path: Path) -> list[str]:
    """Split files and topic tree; returns the command-line options pointing at tmp_path."""
    splits = tmp_path / "splits"
    splits.mkdir()
    for name, standards in (("nist", [NIST]), ("pool", [ISO, CWE])):
        dev = [c for s in standards for c in DEV[s]]
        test = [c for s in standards for c in TEST[s]]
        split = {
            "name": name,
            "standards": standards,
            "status": "official",
            "seed": 1,
            "stratify_by": "standard",
            "n_cases": len(dev) + len(test),
            "dev": dev,
            "test": test,
            "per_stratum": {},
        }
        (splits / f"{name}.json").write_text(json.dumps(split))
    topics = tmp_path / "topics.jsonl"
    tree = [{"cre_id": "t00", "name": "gold", "parent_cre_ids": ["t01"]}]
    tree += [{"cre_id": f"t{i:02d}", "name": f"topic {i}"} for i in range(1, 50)]
    topics.write_text("".join(json.dumps(t) + "\n" for t in tree))
    return [
        "--candidates-dir",
        str(tmp_path / "candidates"),
        "--topics",
        str(topics),
        "--splits-dir",
        str(splits),
        "--out",
        str(tmp_path / "STEP6-RESULTS.md"),
        "--trials-log",
        str(tmp_path / "dev-trials.log"),
    ]


def write_base(tmp_path: Path, rank: int = 15) -> None:
    """Base step 1b: the gold topic at `rank` in every DEV case (15 = found at 20, not 10)."""
    base_meta = {"depth": 50, "rrf_k": 60, "model": "BAAI/bge-m3"}
    write_run(tmp_path / "candidates" / "step1b", dict.fromkeys(ALL_DEV, rank), base_meta)


def write_seed(tmp_path: Path, seed: int, rank: int, meta: dict[str, Any] | None = None) -> None:
    """One fine-tuned seed's folder with the gold topic at `rank` in every DEV case."""
    name = f"step6-seed{seed}"
    folder = tmp_path / "candidates" / name
    write_run(folder, dict.fromkeys(ALL_DEV, rank), seed_meta(name) if meta is None else meta)


def report(tmp_path: Path) -> str:
    """The generated report's text."""
    return (tmp_path / "STEP6-RESULTS.md").read_text()


def test_gate_passes_when_seed_1_is_clearly_better(tmp_path: Path) -> None:
    args = setup_inputs(tmp_path)
    write_base(tmp_path, rank=15)
    write_seed(tmp_path, 1, rank=1)
    assert main(args) == 0
    text = report(tmp_path)
    lines = text.splitlines()
    assert lines[0].startswith("# Step 6 results")
    assert "Generated by `uv run python -m scripts.compare_step6`" in lines[2]
    assert "do not edit" in lines[2]
    assert lines[4].startswith(f"**Gate (seed 1 only): {GATE_PASSED}.")  # the gate comes first
    assert "Combined-DEV recall@10, step6-seed1 - base step 1b: +1.0000 [+1.000, +1.000]" in text
    assert "(paired 95% CI, n=8)" in text
    assert "step6-seed2: missing; step6-seed3: missing" in text
    assert "Missing: step6-seed2, step6-seed3." in text
    assert "step6-seed1 (model.safetensors sha256 abababababab...)" in text


def test_gate_is_not_passed_on_a_tie_even_if_another_seed_is_better(tmp_path: Path) -> None:
    args = setup_inputs(tmp_path)
    write_base(tmp_path, rank=15)
    write_seed(tmp_path, 1, rank=15)  # the same ranking as base
    write_seed(tmp_path, 2, rank=1)
    main(args)
    text = report(tmp_path)
    assert text.splitlines()[4].startswith(f"**Gate (seed 1 only): {GATE_FAILED}.")
    assert "+0.0000 [+0.000, +0.000]" in text.splitlines()[4]
    assert "step6-seed2: +1.0000 [+1.000, +1.000]; step6-seed3: missing" in text
    assert "| recall@10 | step6-seed2 | +1.0000 [+1.000, +1.000] | improvement |" in text
    assert "| recall@10 | step6-seed1 | +0.0000 [+0.000, +0.000] | no clear difference |" in text


def test_without_seed_1_the_gate_is_not_computed(tmp_path: Path) -> None:
    args = setup_inputs(tmp_path)
    write_base(tmp_path)
    write_seed(tmp_path, 2, rank=1)
    main(args)
    text = report(tmp_path)
    assert "gate not computed: step6-seed1's candidates are missing" in text.splitlines()[4]
    assert GATE_PASSED not in text
    assert "Missing: step6-seed1, step6-seed3." in text


def test_every_metric_set_and_table_is_reported(tmp_path: Path) -> None:
    args = setup_inputs(tmp_path)
    write_base(tmp_path, rank=15)
    write_seed(tmp_path, 1, rank=1)
    main(args)
    text = report(tmp_path)
    for heading in (
        "## combined DEV (n=8)",
        "## NIST dev (n=3)",
        "## pool DEV (ISO+CWE) (n=5)",
        "## ISO 27001 dev (n=2)",
        "## CWE dev (n=3)",
        "## Secondary: hierarchy-aware recall@5 (never decides anything)",
        "## base step 1b ceiling: recall@10, @20, @50",
    ):
        assert heading in text
    # Base: gold at rank 15, so missed at 5 and 10, found at 20 and 50; MRR is cut at 10.
    assert "| recall@5 | 0.0000 [0.000, 0.000] | 1.0000 [1.000, 1.000] |" in text
    assert "| recall@20 | 1.0000 [1.000, 1.000] | 1.0000 [1.000, 1.000] |" in text
    assert "| mrr | 0.0000 [0.000, 0.000] | 1.0000 [1.000, 1.000] |" in text
    assert "| recall@20 | step6-seed1 | +0.0000 [+0.000, +0.000] | no clear difference |" in text
    # Secondary: base finds the gold topic's parent t01 at rank 1, so it counts as found.
    assert "| combined DEV | 1.0000 [1.000, 1.000] | 1.0000 [1.000, 1.000] |" in text
    assert (
        "| combined DEV | 0.0000 [0.000, 0.000] | 1.0000 [1.000, 1.000] "
        "| 1.0000 [1.000, 1.000] |" in text
    )  # the ceiling row: recall@10, @20, @50


def test_the_report_names_no_case_and_no_query(tmp_path: Path) -> None:
    args = setup_inputs(tmp_path)
    write_base(tmp_path)
    write_seed(tmp_path, 1, rank=1)
    main(args)
    text = report(tmp_path)
    for case_id in ALL_DEV:
        assert case_id not in text
    assert "made-up query" not in text


def test_the_report_is_the_same_on_every_run(tmp_path: Path) -> None:
    args = setup_inputs(tmp_path)
    write_base(tmp_path)
    write_seed(tmp_path, 1, rank=3)
    main(args)
    first = report(tmp_path)
    main(args)
    assert report(tmp_path) == first


def test_no_seed_yet_writes_nothing(tmp_path: Path) -> None:
    args = setup_inputs(tmp_path)
    write_base(tmp_path)
    with pytest.raises(SystemExit, match="no step-6 candidates yet"):
        main(args)
    assert not (tmp_path / "STEP6-RESULTS.md").exists()


def test_a_test_case_anywhere_stops_the_report(tmp_path: Path) -> None:
    args = setup_inputs(tmp_path)
    write_base(tmp_path)
    write_seed(tmp_path, 1, rank=1)
    with (tmp_path / "candidates" / "step6-seed1" / "cwe.jsonl").open("a") as f:
        f.write(json.dumps(row("CWE:9", 1)) + "\n")  # a TEST case id
    with pytest.raises(SystemExit, match="not a DEV case"):
        main(args)
    assert not (tmp_path / "STEP6-RESULTS.md").exists()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"split": "test"}, "expected 'step6-seed1' on dev"),
        ({"model": "step6-seed2"}, "expected 'step6-seed1' on dev"),
        ({"depth": 20}, "depth 20 differs"),
        ({"rrf_k": 10}, "rrf_k 10 differs"),
    ],
)
def test_a_seed_cached_differently_is_refused(
    tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    args = setup_inputs(tmp_path)
    write_base(tmp_path)
    write_seed(tmp_path, 1, rank=1, meta=seed_meta("step6-seed1", **changes))
    with pytest.raises(SystemExit, match=message):
        main(args)
    assert not (tmp_path / "STEP6-RESULTS.md").exists()


def test_an_unfinished_seed_folder_is_refused(tmp_path: Path) -> None:
    args = setup_inputs(tmp_path)
    write_base(tmp_path)
    folder = tmp_path / "candidates" / "step6-seed1"
    write_run(folder, dict.fromkeys(ALL_DEV, 1), meta=None)
    with pytest.raises(SystemExit, match="did not finish"):
        main(args)
    (folder / "meta.json").write_text(json.dumps(seed_meta("step6-seed1")))
    (folder / "cwe.jsonl").unlink()
    with pytest.raises(SystemExit, match="cwe.jsonl is missing"):
        main(args)


def test_short_candidate_lists_are_refused(tmp_path: Path) -> None:
    args = setup_inputs(tmp_path)
    write_base(tmp_path)
    write_seed(tmp_path, 1, rank=1)
    path = tmp_path / "candidates" / "step6-seed1" / "cwe.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["candidates"] = rows[0]["candidates"][:20]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="fewer than 50 candidates"):
        main(args)


def test_a_seed_with_other_cases_or_gold_is_refused(tmp_path: Path) -> None:
    args = setup_inputs(tmp_path)
    write_base(tmp_path)
    ranks = dict.fromkeys(ALL_DEV, 1)
    del ranks["CWE:3"]
    write_run(tmp_path / "candidates" / "step6-seed1", ranks, seed_meta("step6-seed1"))
    with pytest.raises(SystemExit, match="cases or gold topics differ"):
        main(args)


def test_paired_diff_matches_cases_by_id_not_position() -> None:
    a = {"x": 0.0, "y": 1.0}
    b = {"y": 1.0, "x": 1.0}
    assert paired_diff(a, b)[0] == 0.5
    with pytest.raises(ValueError, match="same cases"):
        paired_diff(a, {"x": 1.0})


def test_base_intervals_equal_those_of_pooled_result_files() -> None:
    # Varied ranks, so the intervals are not degenerate.
    ranks = dict(zip(ALL_DEV, [1, 3, 7, 12, 2, 40, 6, 1], strict=True))
    run = {s: [row(c, ranks[c]) for c in DEV[s]] for s in DEV}
    scores = score_sets(run, neighbours={})
    results = [
        {
            "run_name": s,
            "config": {"k_max": 10, "split": {"part": "dev"}},
            "cases": [
                {
                    "case_id": r["case_id"],
                    "gold_cre_ids": r["gold_cre_ids"],
                    "retrieved": r["candidates"][:10],
                }
                for r in run[s]
            ],
        }
        for s in DEV
    ]
    pooled = pool_results(results, "combined")
    for metric in ("recall@5", "recall@10", "mrr"):
        mean, low, high = mean_ci(scores["combined DEV"][metric])
        assert round(mean, 6) == pooled["metrics"][metric]
        assert [round(low, 6), round(high, 6)] == pooled["metrics_ci"][metric]


def test_the_gate_reads_seed_1_and_combined_recall_at_10_only() -> None:
    assert compare_step6.GATE_SEED == 1
    assert compare_step6.GATE_METRIC == "recall@10"
    assert compare_step6.COMBINED == "combined DEV"
    assert compare_step6.MRR_CUT == 10


def test_log_new_trials_adds_each_seed_and_standard_once(tmp_path: Path) -> None:
    from scripts import compare_step6

    by_case = {"recall@5": {"a": 1.0, "b": 0.0}}
    scores = {name: by_case for name in compare_step6.TRIAL_SETS}
    log = tmp_path / "dev-trials.log"
    meta = {"step6-seed1": {"weights_sha256": {"model.safetensors": "abc"}}}
    assert compare_step6.log_new_trials(log, {"step6-seed1": scores}, meta) == 3
    assert compare_step6.log_new_trials(log, {"step6-seed1": scores}, meta) == 0  # no duplicates
    retrained = {"step6-seed1": {"weights_sha256": {"model.safetensors": "def"}}}
    assert compare_step6.log_new_trials(log, {"step6-seed1": scores}, retrained) == 3
    lines = log.read_text().splitlines()
    assert len(lines) == 6 and '"w2_dev_s6a_step6-seed1_cwe"' in lines[2]
    assert '"recall@5": 0.5' in lines[0] and '"part": "dev"' in lines[0]
