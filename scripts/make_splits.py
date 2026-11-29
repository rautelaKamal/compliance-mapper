"""Create the committed dev/test split files in splits/ (run once, before week 2).

Run: uv run python -m scripts.make_splits [--force]

Refuses to overwrite existing split files unless --force is given: the whole point of a
fixed split is that it never moves. Prints the dev/test sizes per file.
"""

import argparse

from compliance_mapper import config
from compliance_mapper.eval_cases import build_eval_cases
from compliance_mapper.records import read_sections
from compliance_mapper.splits import (
    SplitFile,
    StratumFn,
    asvs_chapter,
    make_split_file,
    nist_family,
    standard_of,
    write_split_file,
)

SPLITS_DIR = config.REPO_ROOT / "splits"
# (file name, standards, status, how to stratify, stratum label)
PLAN: list[tuple[str, list[str], str, StratumFn, str]] = [
    ("nist-800-53-v5", ["NIST 800-53 v5"], "official", nist_family, "NIST control family"),
    ("asvs", ["ASVS"], "easy case", asvs_chapter, "ASVS chapter"),
    ("pool-iso-27001-cwe", ["ISO 27001", "CWE"], "proposed", standard_of, "standard"),
]


def main() -> int:
    """Build every planned split from the current cases and write the files."""
    parser = argparse.ArgumentParser(description="Write the fixed dev/test split files")
    parser.add_argument("--force", action="store_true", help="overwrite existing split files")
    args = parser.parse_args()

    sections = read_sections(config.SECTIONS_JSONL)
    for name, standards, status, stratum_of, label in PLAN:
        path = SPLITS_DIR / f"{name}.json"
        if path.exists() and not args.force:
            raise SystemExit(f"{path} exists; splits are fixed (use --force only on purpose)")
        case_ids = [c.case_id for s in standards for c in build_eval_cases(sections, s)]
        split: SplitFile = make_split_file(name, standards, status, case_ids, stratum_of, label)
        write_split_file(split, SPLITS_DIR)
        print(
            f"{name}: {split.n_cases} cases -> dev {len(split.dev)} / test {len(split.test)} "
            f"({status}; stratified by {label}, {len(split.per_stratum)} strata)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
