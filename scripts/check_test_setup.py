"""Checks before and during the final TEST run that never print a metric (docs/TEST-RUN.md).

Run:
  uv run python -m scripts.check_test_setup rankings <result A.json> <result B.json>
  uv run python -m scripts.check_test_setup configs

rankings: do two result files rank the same top 10 for every case they share? Used in
the preflight: the baseline and step 1b re-run on NIST DEV into a scratch folder must give
exactly the committed DEV lists, which shows that the index, data, model and code still
reproduce DEV before the TEST half is read.

configs: does every TEST run of the baseline and step 1b have exactly the configuration of
its DEV run (all of `config` except the split)? Run after the six run_eval commands, before
the verifier builds on them, so a mistyped flag is caught early.

Both print counts and setting names only, never a metric, and exit 1 on any difference.
"""

import json
import sys
from pathlib import Path
from typing import Any

from compliance_mapper import config
from scripts.compare_steps import runs_of
from scripts.make_test_report import TEST_STEPS, ranking_differences

# The run_eval steps whose TEST configuration is typed by hand in docs/TEST-RUN.md; step
# 5's configuration is built by verify_candidates itself.
CHECKED_STEPS = ("baseline", "step 1b")


def read_result(path: Path) -> dict[str, Any]:
    """One result file, as written by the runner."""
    result: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return result


def config_differences(dev_config: dict[str, Any], test_config: dict[str, Any]) -> list[str]:
    """The setting names whose values differ between a DEV and a TEST run (split ignored)."""
    keys = (set(dev_config) | set(test_config)) - {"split"}
    return sorted(k for k in keys if dev_config.get(k) != test_config.get(k))


def check_rankings(path_a: Path, path_b: Path) -> int:
    """Print how many shared cases have a different top 10; 0 on none, 1 otherwise."""
    common, differ = ranking_differences(read_result(path_a), read_result(path_b))
    print(
        f"{path_a.name} vs {path_b.name}: {common} shared cases, {differ} with a different top 10"
    )
    return 0 if common > 0 and differ == 0 else 1


def check_configs() -> int:
    """Compare each TEST run of the baseline and step 1b with its DEV run; 0 if all equal."""
    problems = 0
    steps = {label: runs for label, _change, runs in TEST_STEPS}
    for label in CHECKED_STEPS:
        for standard, test_name in steps[label].items():
            dev_name = runs_of(label)[standard]
            test_path = config.RESULTS_DIR / "test" / f"{test_name}.json"
            if not test_path.exists():
                print(f"{test_name}: MISSING")
                problems += 1
                continue
            dev_config = read_result(config.RESULTS_DIR / f"{dev_name}.json")["config"]
            diff = config_differences(dev_config, read_result(test_path)["config"])
            status = f"DIFFERS: {', '.join(diff)}" if diff else f"same config as {dev_name}"
            print(f"{test_name}: {status}")
            problems += bool(diff)
    return 0 if problems == 0 else 1


def main(argv: list[str] | None = None) -> int:
    """Dispatch to the rankings or configs check."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) == 3 and args[0] == "rankings":
        return check_rankings(Path(args[1]), Path(args[2]))
    if args == ["configs"]:
        return check_configs()
    raise SystemExit("usage: check_test_setup rankings A.json B.json | check_test_setup configs")


if __name__ == "__main__":
    raise SystemExit(main())
