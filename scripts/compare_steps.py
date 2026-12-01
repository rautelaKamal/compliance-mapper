"""Compare two ablation steps on every DEV set and every metric (paired bootstrap).

Run: uv run python -m scripts.compare_steps "step 1b" "step 4"

For NIST dev, ISO 27001 dev, CWE dev, pool DEV (ISO + CWE) and combined DEV, prints each
metric (recall@1, recall@5, recall@10, MRR) for both steps, the mean per-case difference
(B - A), its paired 95% CI and the verdict, using scripts.compare_runs. Decisions still
use combined DEV recall@5 only (docs/EVAL-RULES.md section 6); the rest is shown for
transparency.
"""

import sys
from typing import Any

from compliance_mapper.pooling import pool_results
from scripts.compare_runs import compare, format_rows
from scripts.make_ablation import CWE, DECLARED, ISO, NIST, STEPS, load


def runs_of(label: str) -> dict[str, str]:
    """The {standard: run name} of a step in the ablation table, by its label."""
    steps = {name: runs for name, _change, runs in STEPS}
    steps |= {name: runs for name, _date, _short, _text, runs in DECLARED}
    if label not in steps:
        raise SystemExit(f"unknown step {label!r}; known: {', '.join(steps)}")
    return steps[label]


def all_sets(runs: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Every DEV set of one step: the three standards, the ISO + CWE pool, and combined."""
    nist, iso, cwe = load(runs[NIST]), load(runs[ISO]), load(runs[CWE])
    return {
        "NIST dev": nist,
        "ISO 27001 dev": iso,
        "CWE dev": cwe,
        "pool DEV (ISO+CWE)": pool_results([iso, cwe], "pool"),
        "combined DEV": pool_results([nist, iso, cwe], "combined"),
    }


def main() -> int:
    """Print the comparison table for each DEV set."""
    if len(sys.argv) != 3:
        raise SystemExit('usage: python -m scripts.compare_steps "step A" "step B"')
    a_label, b_label = sys.argv[1], sys.argv[2]
    a_sets, b_sets = all_sets(runs_of(a_label)), all_sets(runs_of(b_label))
    for name, a in a_sets.items():
        print(f"\n## {name}: A = {a_label}, B = {b_label} (n={a['metrics']['n_cases']})")
        print(format_rows(compare(a, b_sets[name])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
