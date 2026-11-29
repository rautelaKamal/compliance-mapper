"""Recompute metrics and bootstrap CIs of existing result files from their per-case records.

Run: uv run python -m scripts.rescore_results results/<run>.json [...]

Nothing is searched again: the metrics are recomputed from the stored retrieved lists and
must equal the stored metrics exactly (the script refuses to write otherwise). It adds
"metrics_ci" and "ci_method" to files written before step 0.3.
"""

import json
import sys
from pathlib import Path

from compliance_mapper.bootstrap import metric_cis
from compliance_mapper.runner import ci_method, compute_metrics, write_result


def rescore(path: Path) -> None:
    """Recompute, check and rewrite one result file."""
    result = json.loads(path.read_text(encoding="utf-8"))
    k_max = result["config"]["k_max"]
    metrics = compute_metrics(result["cases"], k_max)
    if metrics != result["metrics"]:
        raise SystemExit(f"{path}: recomputed metrics differ from stored ones; not writing")
    result["metrics_ci"] = metric_cis(result["cases"], k_max)
    result["ci_method"] = ci_method()
    write_result(result, path)
    print(f"{path.name}: recall@5 {metrics['recall@5']:.4f} CI {result['metrics_ci']['recall@5']}")


def main() -> int:
    """Rescore every path given on the command line."""
    for arg in sys.argv[1:]:
        rescore(Path(arg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
