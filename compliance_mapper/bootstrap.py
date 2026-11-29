"""Bootstrap confidence intervals for eval metrics (docs/EVAL-RULES.md).

Why: with a few hundred cases, a metric moves by a few points just from WHICH cases happen
to be in the test set. The bootstrap estimates that noise: resample the cases with
replacement many times, recompute the mean each time, and take the middle 95% of those
means as the interval.

- bootstrap_ci: 95% CI of one run's metric (1,000 resamples, fixed seed).
- paired_bootstrap: CI of the DIFFERENCE between two runs on the same cases. Resampling
  per-case differences keeps each case paired with itself, which is much more sensitive
  than comparing two separate CIs.
- A change counts as an improvement only if the paired CI of the difference excludes zero.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

from compliance_mapper.metrics import recall_at_k, reciprocal_rank

N_RESAMPLES = 1000
BOOTSTRAP_SEED = 20261129
CI_LEVEL = 0.95
METRIC_KS = (1, 5, 10)
METRICS = ("recall@1", "recall@5", "recall@10", "mrr")


def per_case_scores(cases: Sequence[dict[str, Any]], k_max: int) -> dict[str, list[float]]:
    """Recompute each metric for every case of a result file, in case order.

    Uses the same metric functions as the runner, so the means equal the run's metrics.
    """
    scores: dict[str, list[float]] = {m: [] for m in METRICS}
    for case in cases:
        retrieved = [cre_id for cre_id, _score in case["retrieved"]]
        gold = case["gold_cre_ids"]
        for k in METRIC_KS:
            scores[f"recall@{k}"].append(recall_at_k(retrieved, gold, k))
        scores["mrr"].append(reciprocal_rank(retrieved, gold, k_max))
    return scores


def resample_means(values: Sequence[float], n_resamples: int, seed: int) -> np.ndarray:
    """Return n_resamples means, each over len(values) values drawn with replacement.

    A fixed seed makes every interval reproducible to the last digit.
    """
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        raise ValueError("cannot bootstrap an empty list")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, data.size, size=(n_resamples, data.size))
    means: np.ndarray = data[picks].mean(axis=1)
    return means


def percentile_interval(means: np.ndarray, level: float = CI_LEVEL) -> tuple[float, float]:
    """Return the (low, high) percentiles holding the middle `level` share of the means."""
    tail = (1.0 - level) / 2.0 * 100.0
    low, high = np.percentile(means, [tail, 100.0 - tail])
    return float(low), float(high)


def bootstrap_ci(
    values: Sequence[float], n_resamples: int = N_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> tuple[float, float]:
    """95% bootstrap confidence interval of the mean of per-case values."""
    return percentile_interval(resample_means(values, n_resamples, seed))


def metric_cis(cases: Sequence[dict[str, Any]], k_max: int) -> dict[str, list[float]]:
    """Return {metric: [low, high]} for recall@1/5/10 and MRR, rounded to 6 decimals."""
    scores = per_case_scores(cases, k_max)
    return {m: [round(x, 6) for x in bootstrap_ci(scores[m])] for m in METRICS}


def paired_differences(
    a_cases: Sequence[dict[str, Any]], b_cases: Sequence[dict[str, Any]], k_max: int
) -> dict[str, list[float]]:
    """Per-case (B - A) differences for each metric; both runs must have the same case ids.

    Cases are matched by case_id, never by position, so a reordered file cannot pair a
    case with the wrong partner.
    """
    a_by_id = {c["case_id"]: c for c in a_cases}
    b_by_id = {c["case_id"]: c for c in b_cases}
    if set(a_by_id) != set(b_by_id):
        raise ValueError("paired comparison needs the same cases in both runs")
    ids = sorted(a_by_id)
    a_scores = per_case_scores([a_by_id[i] for i in ids], k_max)
    b_scores = per_case_scores([b_by_id[i] for i in ids], k_max)
    return {m: [b - a for a, b in zip(a_scores[m], b_scores[m], strict=True)] for m in METRICS}


def paired_bootstrap(
    a_cases: Sequence[dict[str, Any]], b_cases: Sequence[dict[str, Any]], k_max: int
) -> dict[str, dict[str, float]]:
    """For each metric: mean difference (B - A) and its paired 95% CI."""
    out: dict[str, dict[str, float]] = {}
    for metric, diffs in paired_differences(a_cases, b_cases, k_max).items():
        low, high = bootstrap_ci(diffs)
        out[metric] = {"diff": float(np.mean(diffs)), "low": low, "high": high}
    return out


def verdict(low: float, high: float) -> str:
    """Apply the improvement rule: only a CI entirely above zero is an improvement."""
    if low > 0:
        return "improvement"
    if high < 0:
        return "worse"
    return "no clear difference"
