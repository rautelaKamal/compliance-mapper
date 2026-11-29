"""Pool several result files into one, e.g. ISO 27001 dev + CWE dev = the pool dev set.

Each standard is searched in its own run, with its own standard held out. Pooling only
concatenates the per-case records and recomputes the metrics and CIs over all of them,
so a pooled number is exactly "the average over every case in the pooled set".
"""

from collections.abc import Sequence
from typing import Any

from compliance_mapper.bootstrap import metric_cis
from compliance_mapper.runner import ci_method, compute_metrics


def split_part(result: dict[str, Any]) -> str:
    """Which split part a result scored ('dev', 'test', 'all'); week-1 files have none."""
    split = result["config"].get("split")
    return str(split["part"]) if split else "all"


def pool_results(results: Sequence[dict[str, Any]], name: str) -> dict[str, Any]:
    """Concatenate the cases of several runs and recompute metrics + CIs over all of them.

    Refuses to pool runs with different k_max or different split parts (mixing dev and
    test cases would break the dev/test rule), or runs that share a case id.
    """
    if not results:
        raise ValueError("nothing to pool")
    k_values = {r["config"]["k_max"] for r in results}
    parts = {split_part(r) for r in results}
    if len(k_values) != 1 or len(parts) != 1:
        raise ValueError(f"cannot pool runs with k_max {k_values} and split parts {parts}")
    cases = sorted((c for r in results for c in r["cases"]), key=lambda c: c["case_id"])
    ids = [c["case_id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("pooled runs share case ids")
    k_max = k_values.pop()
    return {
        "run_name": name,
        "config": {
            "pooled_from": [r["run_name"] for r in results],
            "k_max": k_max,
            "split_part": parts.pop(),
        },
        "metrics": compute_metrics(cases, k_max),
        "metrics_ci": metric_cis(cases, k_max),
        "ci_method": ci_method(),
        "cases": cases,
    }
