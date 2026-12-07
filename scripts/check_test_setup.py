"""Checks before and during the final TEST run that never print a metric (docs/TEST-RUN.md).

Run:
  uv run python -m scripts.check_test_setup rankings <result A.json> <result B.json>
  uv run python -m scripts.check_test_setup configs
  uv run python -m scripts.check_test_setup candidates <folder A> <folder B>

rankings: do two result files rank the same top 10 for every case they share? Used in
the preflight: the baseline and step 1b re-run on NIST DEV into a scratch folder must give
exactly the committed DEV lists, which shows that the index, data, model and code still
reproduce DEV before the TEST half is read.

configs: does every TEST run of the baseline and step 1b have exactly the configuration of
its DEV run (all of `config` except the split)? Run after the six run_eval commands, before
the verifier builds on them, so a mistyped flag is caught early.

candidates: do two candidate folders (scripts.cache_candidates output) hold the same cases
with the same top 10 for each of the three standards? Used in the preflight for step 6b:
the seed-1 model, downloaded again, re-caches the DEV candidates into a scratch folder,
and they must give exactly the pinned DEV candidates' top 10 (what the verifier sees),
which shows that the model, index and code still reproduce DEV before the TEST half is
read. The number of cases whose top 50 differs is printed too, for information.

All print counts and setting names only, never a metric, and exit 1 on any difference.
"""

import json
import sys
from pathlib import Path
from typing import Any

from compliance_mapper import config
from compliance_mapper.records import read_jsonl
from scripts.cache_candidates import STANDARDS, slug_of
from scripts.compare_steps import runs_of
from scripts.make_test_report import TEST_STEPS, ranking_differences

# The run_eval steps whose TEST configuration is typed by hand in docs/TEST-RUN.md; step
# 6b's configuration is built by verify_candidates itself.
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


def candidate_lists(path: Path) -> dict[str, list[str]]:
    """{case_id: candidate ids in order} of one cached candidate file."""
    return {row["case_id"]: [c[0] for c in row["candidates"]] for row in read_jsonl(path)}


def candidate_differences(a: dict[str, list[str]], b: dict[str, list[str]]) -> tuple[int, int, int]:
    """(cases in only one file, shared cases with a different top 10, with a different list)."""
    shared = set(a) & set(b)
    only_one = len(set(a) ^ set(b))
    top10 = sum(1 for c in shared if a[c][:10] != b[c][:10])
    full = sum(1 for c in shared if a[c] != b[c])
    return only_one, top10, full


def check_candidates(folder_a: Path, folder_b: Path) -> int:
    """Compare two candidate folders standard by standard; 0 if every top 10 is the same."""
    problems = 0
    for standard in STANDARDS:
        name = f"{slug_of(standard)}.jsonl"
        if not (folder_a / name).exists() or not (folder_b / name).exists():
            print(f"{name}: MISSING in one folder")
            problems += 1
            continue
        a, b = candidate_lists(folder_a / name), candidate_lists(folder_b / name)
        only_one, top10, full = candidate_differences(a, b)
        print(
            f"{name}: {len(a)} vs {len(b)} cases, {only_one} in only one file, "
            f"{top10} with a different top 10, {full} with a different top 50"
        )
        problems += only_one > 0 or top10 > 0 or not a
    return 0 if problems == 0 else 1


def main(argv: list[str] | None = None) -> int:
    """Dispatch to the rankings, configs or candidates check."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) == 3 and args[0] == "rankings":
        return check_rankings(Path(args[1]), Path(args[2]))
    if args == ["configs"]:
        return check_configs()
    if len(args) == 3 and args[0] == "candidates":
        return check_candidates(Path(args[1]), Path(args[2]))
    raise SystemExit(
        "usage: check_test_setup rankings A.json B.json | check_test_setup configs "
        "| check_test_setup candidates FOLDER_A FOLDER_B"
    )


if __name__ == "__main__":
    raise SystemExit(main())
