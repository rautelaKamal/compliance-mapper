"""Tests for pooling per-standard result files into one set."""

from typing import Any

import pytest

from compliance_mapper.pooling import pool_results


def run(name: str, part: str, cases: list[tuple[str, bool]]) -> dict[str, Any]:
    """A minimal result file: each case either hits gold 'g' at rank 1 or misses."""
    return {
        "run_name": name,
        "config": {"k_max": 10, "split": {"part": part}},
        "cases": [
            {
                "case_id": cid,
                "gold_cre_ids": ["g"],
                "retrieved": [["g" if hit else "x", 0.5]],
                "first_hit_rank": 1 if hit else None,
            }
            for cid, hit in cases
        ],
    }


def test_pooled_metric_is_the_mean_over_all_cases() -> None:
    # ISO: 1 hit of 2; CWE: 2 hits of 2 -> pooled recall@5 = 3 hits / 4 cases = 0.75.
    # (Equal set sizes here; the next test shows pooling weights by case count.)
    iso = run("iso", "dev", [("ISO 27001:a", True), ("ISO 27001:b", False)])
    cwe = run("cwe", "dev", [("CWE:1", True), ("CWE:2", True)])
    pooled = pool_results([iso, cwe], "pool")
    assert pooled["metrics"]["n_cases"] == 4
    assert pooled["metrics"]["recall@5"] == pytest.approx(0.75)
    assert pooled["config"]["pooled_from"] == ["iso", "cwe"]


def test_pooling_weights_by_case_count() -> None:
    # 1 hit of 1 (ISO) + 0 hits of 3 (CWE) -> 1/4 = 0.25, not the mean of means 0.5.
    iso = run("iso", "dev", [("ISO 27001:a", True)])
    cwe = run("cwe", "dev", [("CWE:1", False), ("CWE:2", False), ("CWE:3", False)])
    assert pool_results([iso, cwe], "p")["metrics"]["recall@5"] == pytest.approx(0.25)


def test_pooling_refuses_mixed_splits_and_shared_ids() -> None:
    with pytest.raises(ValueError):
        pool_results([run("a", "dev", [("X:1", True)]), run("b", "test", [("Y:1", True)])], "p")
    with pytest.raises(ValueError):
        pool_results([run("a", "dev", [("X:1", True)]), run("b", "dev", [("X:1", True)])], "p")
