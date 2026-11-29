"""Tests for bootstrap confidence intervals and the paired comparison."""

from typing import Any

import pytest

from compliance_mapper.bootstrap import (
    bootstrap_ci,
    metric_cis,
    paired_bootstrap,
    paired_differences,
    per_case_scores,
    verdict,
)


def case(case_id: str, gold: list[str], retrieved: list[str]) -> dict[str, Any]:
    """A result-file case with dummy scores."""
    return {"case_id": case_id, "gold_cre_ids": gold, "retrieved": [[r, 0.5] for r in retrieved]}


def test_constant_values_give_a_zero_width_interval() -> None:
    # Every resample of [1, 1, 1, 1] has mean 1, so the CI is exactly [1, 1].
    assert bootstrap_ci([1.0, 1.0, 1.0, 1.0]) == (1.0, 1.0)


def test_interval_contains_the_mean_and_is_reproducible() -> None:
    values = [0.0] * 70 + [1.0] * 30  # mean 0.3
    low, high = bootstrap_ci(values)
    assert low < 0.3 < high
    assert (low, high) == bootstrap_ci(values)  # fixed seed -> same numbers every time
    assert low > 0.18 and high < 0.42  # roughly 0.3 +/- 2 * sqrt(0.3*0.7/100) = +/- 0.09


def test_empty_values_are_refused() -> None:
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_per_case_scores_match_hand_worked_metrics() -> None:
    # gold {b}: retrieved [x, y, b] -> recall@1 0, recall@5 1, RR 1/3.
    scores = per_case_scores([case("c1", ["b"], ["x", "y", "b"])], k_max=10)
    assert scores["recall@1"] == [0.0]
    assert scores["recall@5"] == [1.0]
    assert scores["mrr"] == [pytest.approx(1 / 3)]


def test_paired_differences_match_cases_by_id_not_position() -> None:
    a = [case("c1", ["g"], ["x"]), case("c2", ["g"], ["g"])]  # c1 miss, c2 hit
    b = [case("c2", ["g"], ["g"]), case("c1", ["g"], ["g"])]  # same cases, reordered
    diffs = paired_differences(a, b, k_max=10)
    assert diffs["recall@1"] == [1.0, 0.0]  # sorted by id: c1 improved, c2 unchanged


def test_paired_comparison_needs_the_same_cases() -> None:
    with pytest.raises(ValueError):
        paired_differences([case("c1", ["g"], [])], [case("c2", ["g"], [])], k_max=10)


def test_paired_bootstrap_detects_a_consistent_gain() -> None:
    # B finds the gold on 40 cases where A missed; never worse -> CI entirely above 0.
    a = [case(f"c{i}", ["g"], ["x"]) for i in range(100)]
    b = [case(f"c{i}", ["g"], ["g"] if i < 40 else ["x"]) for i in range(100)]
    r = paired_bootstrap(a, b, k_max=10)["recall@5"]
    assert r["diff"] == pytest.approx(0.4)
    assert verdict(r["low"], r["high"]) == "improvement"


def test_verdict_rule() -> None:
    assert verdict(0.01, 0.05) == "improvement"
    assert verdict(-0.01, 0.05) == "no clear difference"
    assert verdict(-0.05, -0.01) == "worse"


def test_metric_cis_cover_every_metric() -> None:
    cis = metric_cis([case("c1", ["g"], ["g"]), case("c2", ["g"], ["x"])], k_max=10)
    assert set(cis) == {"recall@1", "recall@5", "recall@10", "mrr"}
    assert all(low <= high for low, high in cis.values())
