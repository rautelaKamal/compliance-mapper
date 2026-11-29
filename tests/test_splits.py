"""Tests for the fixed, stratified dev/test split."""

from pathlib import Path

import pytest

from compliance_mapper.splits import (
    asvs_chapter,
    find_split,
    make_split_file,
    nist_family,
    select_case_ids,
    stratified_split,
    write_split_file,
)

NIST_IDS = [f"NIST 800-53 v5:{fam}-{i} Title" for fam in ("AC", "AU", "SC") for i in range(1, 8)]


def test_strata_helpers() -> None:
    assert nist_family("NIST 800-53 v5:AC-1 POLICY AND PROCEDURES") == "AC"
    assert nist_family("NIST 800-53 v5:SC-23(1)") == "SC"
    assert asvs_chapter("ASVS:V14.5.4") == "V14"


def test_split_is_disjoint_complete_and_balanced() -> None:
    dev, test = stratified_split(NIST_IDS, nist_family, seed=1)
    assert set(dev) | set(test) == set(NIST_IDS)
    assert not set(dev) & set(test)
    # 3 families of 7 (odd): the extra case alternates test, dev, test -> 10 dev / 11 test.
    assert (len(dev), len(test)) == (10, 11)
    for fam in ("AC", "AU", "SC"):
        n_dev = sum(1 for c in dev if nist_family(c) == fam)
        assert n_dev in (3, 4)  # every family split within one case of half


def test_split_depends_only_on_ids_and_seed() -> None:
    assert stratified_split(NIST_IDS, nist_family, 7) == stratified_split(
        list(reversed(NIST_IDS)), nist_family, 7
    )
    assert stratified_split(NIST_IDS, nist_family, 7) != stratified_split(NIST_IDS, nist_family, 8)


def test_split_file_round_trip_and_lookup(tmp_path: Path) -> None:
    split = make_split_file("nist", ["NIST 800-53 v5"], "official", NIST_IDS, nist_family, "fam")
    write_split_file(split, tmp_path)
    path, found = find_split(tmp_path, "NIST 800-53 v5")
    assert path.name == "nist.json"
    assert found == split
    assert select_case_ids(found, "all") == set(NIST_IDS)
    assert found.per_stratum["AC"] == [
        sum(1 for c in found.dev if "AC-" in c),
        7 - sum(1 for c in found.dev if "AC-" in c),
    ]
    with pytest.raises(ValueError):
        find_split(tmp_path, "ASVS")
    with pytest.raises(ValueError):
        select_case_ids(found, "everything")


def test_committed_nist_split_is_150_150() -> None:
    repo = Path(__file__).resolve().parent.parent
    _, split = find_split(repo / "splits", "NIST 800-53 v5")
    assert (len(split.dev), len(split.test), split.status) == (150, 150, "official")
    assert not set(split.dev) & set(split.test)
