"""Run every eval case through a search function and score it (docs/CONTRACTS.md s.6).

The runner does not know how search works (numpy or SQL); it only calls a SearchFn. It is
deterministic: the same cases and the same search results always give byte-identical JSON.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from compliance_mapper.bootstrap import BOOTSTRAP_SEED, CI_LEVEL, N_RESAMPLES, metric_cis
from compliance_mapper.contracts import SearchFn
from compliance_mapper.eval_cases import EvalCase
from compliance_mapper.metrics import (
    first_hit_rank,
    mean,
    rank_results,
    recall_at_k,
    reciprocal_rank,
)

# The recall cut-offs the result file reports (keys "recall@1", "recall@5", "recall@10").
RECALL_KS = (1, 5, 10)

# Scores in the result file are rounded so tiny float noise does not show up in diffs.
SCORE_DECIMALS = 6


def check_one_standard(cases: Sequence[EvalCase], exclude_standard: str) -> None:
    """Raise ValueError unless there are cases and all of them come from exclude_standard.

    This is the leakage guard: the index we search must exclude exactly the standard the
    questions come from. Mixing standards would let one standard's text answer another's.
    """
    if not cases:
        raise ValueError("no eval cases to run")
    standards = sorted({case.standard_name for case in cases})
    if standards != [exclude_standard]:
        raise ValueError(
            f"all cases must come from exclude_standard={exclude_standard!r}, got {standards}"
        )


def build_config(config: dict[str, Any], exclude_standard: str, k_max: int) -> dict[str, Any]:
    """Return a copy of config with "standard" and "k_max" set to the values actually used.

    Raises ValueError if the caller's config says something different, so the result file
    can never describe a run that did not happen.
    """
    merged = dict(config)
    for key, value in (("standard", exclude_standard), ("k_max", k_max)):
        if key in merged and merged[key] != value:
            raise ValueError(f"config[{key!r}]={merged[key]!r} but the run uses {value!r}")
        merged[key] = value
    return merged


def run_case(
    case: EvalCase, search_fn: SearchFn, exclude_standard: str, k_max: int
) -> dict[str, Any]:
    """Search one case and return its per-case record for the result file.

    The search output is passed through rank_results (score desc, cre_id asc, no
    duplicates) before cutting to k_max, so ties are ordered the same way on every run.
    """
    raw = search_fn(case.query_text, k_max, exclude_standard)
    ranked = rank_results(raw)[:k_max]
    retrieved_ids = [cre_id for cre_id, _ in ranked]
    return {
        "case_id": case.case_id,
        "gold_cre_ids": list(case.gold_cre_ids),
        "retrieved": [[cre_id, round(score, SCORE_DECIMALS)] for cre_id, score in ranked],
        "first_hit_rank": first_hit_rank(retrieved_ids, case.gold_cre_ids, k_max),
    }


def compute_metrics(case_records: Sequence[dict[str, Any]], k_max: int) -> dict[str, Any]:
    """Return n_cases, mean recall@1/5/10 and MRR from the per-case records.

    The metrics are computed from the same retrieved lists written to the file, so anyone
    can recompute them from the JSON alone. Values are rounded to 6 decimals.
    """
    retrieved = [[cre_id for cre_id, _ in record["retrieved"]] for record in case_records]
    gold = [record["gold_cre_ids"] for record in case_records]
    metrics: dict[str, Any] = {"n_cases": len(case_records)}
    for k in RECALL_KS:
        recalls = [recall_at_k(r, g, k) for r, g in zip(retrieved, gold, strict=True)]
        metrics[f"recall@{k}"] = round(mean(recalls), SCORE_DECIMALS)
    reciprocal_ranks = [reciprocal_rank(r, g, k_max) for r, g in zip(retrieved, gold, strict=True)]
    metrics["mrr"] = round(mean(reciprocal_ranks), SCORE_DECIMALS)
    return metrics


def run_eval(
    cases: Sequence[EvalCase],
    search_fn: SearchFn,
    exclude_standard: str,
    k_max: int,
    run_name: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Run all cases and return the result dict in the docs/CONTRACTS.md section 6 shape.

    Every search call gets exclude_standard = the cases' standard (checked first), so the
    index never contains the standard being tested. k_max must be at least 10 because the
    file always reports recall@10. Cases are processed in case_id order.
    """
    check_one_standard(cases, exclude_standard)
    if k_max < max(RECALL_KS):
        raise ValueError(f"k_max must be at least {max(RECALL_KS)}, got {k_max}")
    ordered = sorted(cases, key=lambda case: case.case_id)
    case_records = [run_case(case, search_fn, exclude_standard, k_max) for case in ordered]
    return {
        "run_name": run_name,
        "config": build_config(config, exclude_standard, k_max),
        "metrics": compute_metrics(case_records, k_max),
        "metrics_ci": metric_cis(case_records, k_max),
        "ci_method": ci_method(),
        "cases": case_records,
    }


def ci_method() -> dict[str, Any]:
    """Describe how metrics_ci was computed, so the file explains its own error bars."""
    return {
        "method": "percentile bootstrap over cases",
        "n_resamples": N_RESAMPLES,
        "seed": BOOTSTRAP_SEED,
        "level": CI_LEVEL,
    }


def result_to_json(result: dict[str, Any]) -> str:
    """Return the result as JSON text: sorted keys, 2-space indent, trailing newline.

    Sorted keys and a fixed layout mean re-runs with the same outcome are byte-identical.
    """
    return json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def write_result(result: dict[str, Any], path: Path) -> None:
    """Write the result JSON to path, creating the parent folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result_to_json(result), encoding="utf-8")


def format_table(result: dict[str, Any]) -> str:
    """Return a small plain-text table of the run's headline numbers for the terminal."""
    config = result["config"]
    metrics = result["metrics"]
    header = (
        f"run={result['run_name']}  standard={config.get('standard')}  "
        f"search={config.get('search')}  model={config.get('model')}"
    )
    columns = ["n_cases"] + [f"recall@{k}" for k in RECALL_KS] + ["mrr"]
    values = [str(metrics["n_cases"])] + [f"{metrics[c]:.4f}" for c in columns[1:]]
    widths = [max(len(c), len(v)) for c, v in zip(columns, values, strict=True)]
    names_row = "  ".join(c.rjust(w) for c, w in zip(columns, widths, strict=True))
    values_row = "  ".join(v.rjust(w) for v, w in zip(values, widths, strict=True))
    table = f"{header}\n{names_row}\n{values_row}\n"
    cis = result.get("metrics_ci")
    if cis:
        ci_values = [""] + [f"[{cis[c][0]:.3f},{cis[c][1]:.3f}]" for c in columns[1:]]
        widths = [max(w, len(v)) for w, v in zip(widths, ci_values, strict=True)]
        rows = [columns, values, ci_values]
        table = f"{header}\n" + "".join(
            "  ".join(v.rjust(w) for v, w in zip(row, widths, strict=True)) + "\n" for row in rows
        )
        table += "(95% bootstrap CI in brackets)\n"
    return table
