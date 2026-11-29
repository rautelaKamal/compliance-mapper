"""Fixed dev/test splits of the eval cases (rules: docs/EVAL-RULES.md).

- Each split is 50/50 with a fixed seed, stratified where possible (NIST by control
  family, ASVS by chapter), so dev and test cover the same kinds of requirements.
- Week-2+ tuning and comparisons use the DEV half only. The TEST half is scored exactly
  once, at the end of the project, and never used to choose settings.
- Splits are written to committed files (splits/*.json) once, so they never change when
  OpenCRE's data changes. Cases that appear later are in neither half and are reported.
"""

import hashlib
import json
import random
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

SPLIT_SEED = 20261129  # fixed once, before week 2; never change it
SPLIT_PARTS = ("dev", "test", "all")

StratumFn = Callable[[str], str]


@dataclass(frozen=True)
class SplitFile:
    """One committed split: which cases are dev and which are test, and how it was made."""

    name: str
    standards: list[str]
    status: str  # "official", "easy case" or "proposed"
    seed: int
    stratify_by: str
    n_cases: int
    dev: list[str]
    test: list[str]
    per_stratum: dict[str, list[int]]  # stratum -> [n_dev, n_test]


def section_id_of(case_id: str) -> str:
    """'NIST 800-53 v5:AC-1 POLICY…' -> 'AC-1 POLICY…' (case ids are '<standard>:<section>')."""
    return case_id.split(":", 1)[1]


def nist_family(case_id: str) -> str:
    """NIST control family of a case: 'AC-1 POLICY AND PROCEDURES' -> 'AC'."""
    match = re.match(r"([A-Z]{2})-", section_id_of(case_id))
    return match.group(1) if match else "other"


def asvs_chapter(case_id: str) -> str:
    """ASVS chapter of a case: 'V2.1.1' -> 'V2'."""
    match = re.match(r"(V\d+)\.", section_id_of(case_id))
    return match.group(1) if match else "other"


def standard_of(case_id: str) -> str:
    """The standard part of a case id, used to stratify a pool of standards."""
    return case_id.split(":", 1)[0]


def stratified_split(
    case_ids: list[str], stratum_of: StratumFn, seed: int
) -> tuple[list[str], list[str]]:
    """Split case ids 50/50 inside every stratum, with a fixed seed: returns (dev, test).

    Steps: group ids by stratum; go through strata in name order; shuffle each stratum's
    sorted ids with ONE random generator seeded once; give the first half to dev. When a
    stratum has an odd count, the extra case goes alternately to test and to dev, so the
    totals stay within one case of 50/50. Same ids + same seed -> same split, always.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for case_id in case_ids:
        groups[stratum_of(case_id)].append(case_id)
    rng = random.Random(seed)
    dev: list[str] = []
    test: list[str] = []
    extra_goes_to_test = True
    for stratum in sorted(groups):
        ids = sorted(groups[stratum])
        rng.shuffle(ids)
        n_dev = len(ids) // 2
        if len(ids) % 2 == 1:
            n_dev += 0 if extra_goes_to_test else 1
            extra_goes_to_test = not extra_goes_to_test
        dev.extend(ids[:n_dev])
        test.extend(ids[n_dev:])
    return sorted(dev), sorted(test)


def count_per_stratum(
    dev: list[str], test: list[str], stratum_of: StratumFn
) -> dict[str, list[int]]:
    """Return {stratum: [n_dev, n_test]} so anyone can see the split is balanced."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for case_id in dev:
        counts[stratum_of(case_id)][0] += 1
    for case_id in test:
        counts[stratum_of(case_id)][1] += 1
    return dict(sorted(counts.items()))


def make_split_file(
    name: str,
    standards: list[str],
    status: str,
    case_ids: list[str],
    stratum_of: StratumFn,
    stratify_by: str,
    seed: int = SPLIT_SEED,
) -> SplitFile:
    """Build the split record for one standard (or a pool of standards)."""
    dev, test = stratified_split(case_ids, stratum_of, seed)
    return SplitFile(
        name=name,
        standards=standards,
        status=status,
        seed=seed,
        stratify_by=stratify_by,
        n_cases=len(case_ids),
        dev=dev,
        test=test,
        per_stratum=count_per_stratum(dev, test, stratum_of),
    )


def split_to_json(split: SplitFile) -> str:
    """JSON text of a split: sorted keys, 2-space indent, trailing newline."""
    return json.dumps(asdict(split), sort_keys=True, indent=2) + "\n"


def write_split_file(split: SplitFile, splits_dir: Path) -> Path:
    """Write splits/<name>.json and return its path."""
    path = splits_dir / f"{split.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(split_to_json(split), encoding="utf-8")
    return path


def read_split_file(path: Path) -> SplitFile:
    """Read one committed split file."""
    return SplitFile(**json.loads(path.read_text(encoding="utf-8")))


def find_split(splits_dir: Path, standard: str) -> tuple[Path, SplitFile]:
    """Return the split file that covers a standard; exactly one must exist."""
    found = [
        (p, s)
        for p in sorted(splits_dir.glob("*.json"))
        if standard in (s := read_split_file(p)).standards
    ]
    if len(found) != 1:
        raise ValueError(f"expected one split file covering {standard!r}, found {len(found)}")
    return found[0]


def file_sha256(path: Path) -> str:
    """SHA-256 of a split file, recorded in every result so the split used is provable."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_case_ids(split: SplitFile, part: str) -> set[str]:
    """Case ids of one part: 'dev', 'test' or 'all' (dev + test)."""
    if part == "dev":
        return set(split.dev)
    if part == "test":
        return set(split.test)
    if part == "all":
        return set(split.dev) | set(split.test)
    raise ValueError(f"unknown split part {part!r}; use one of {SPLIT_PARTS}")
