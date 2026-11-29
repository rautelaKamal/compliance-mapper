"""Compare two eval runs on the same cases with a paired bootstrap (docs/EVAL-RULES.md).

Run: uv run python -m scripts.compare_runs results/A.json results/B.json

Prints, per metric: A, B, the mean per-case difference (B - A), its paired 95% CI and the
verdict. Rule: B is an improvement over A only if the whole CI is above zero.
"""

import json
import sys
from pathlib import Path
from typing import Any

from compliance_mapper.bootstrap import METRICS, paired_bootstrap, verdict


def load(path: Path) -> dict[str, Any]:
    """Read one result file."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def compare(a: dict[str, Any], b: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one row per metric with both values, the difference, its CI and the verdict."""
    if a["config"]["k_max"] != b["config"]["k_max"]:
        raise SystemExit("runs use different k_max")
    paired = paired_bootstrap(a["cases"], b["cases"], a["config"]["k_max"])
    return [
        {
            "metric": m,
            "a": a["metrics"][m],
            "b": b["metrics"][m],
            **paired[m],
            "verdict": verdict(paired[m]["low"], paired[m]["high"]),
        }
        for m in METRICS
    ]


def format_rows(rows: list[dict[str, Any]]) -> str:
    """Plain-text table of the comparison."""
    lines = [f"{'metric':<10} {'A':>7} {'B':>7} {'B-A':>8}  {'paired 95% CI':<19} verdict"]
    for r in rows:
        ci = f"[{r['low']:+.3f}, {r['high']:+.3f}]"
        lines.append(
            f"{r['metric']:<10} {r['a']:>7.4f} {r['b']:>7.4f} {r['diff']:>+8.4f}  {ci:<19} "
            f"{r['verdict']}"
        )
    return "\n".join(lines)


def main() -> int:
    """Compare the two result files named on the command line."""
    if len(sys.argv) != 3:
        raise SystemExit("usage: python -m scripts.compare_runs A.json B.json")
    a, b = load(Path(sys.argv[1])), load(Path(sys.argv[2]))
    print(f"A = {a['run_name']}\nB = {b['run_name']}")
    print(format_rows(compare(a, b)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
