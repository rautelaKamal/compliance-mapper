"""Leakage tests for the committed step-6 training data (step6/data/), run in CI.

The owner's rule: no DEV or TEST case id, and no NIST 800-53 v5, ISO 27001 or CWE section
id or title, anywhere in the training data. The rules a-f below are those of
compliance_mapper/training_pairs.py, checked on committed files only: step6/data/*, the
split files (case ids) and eval_gate/sections.jsonl (CWE DEV titles).

Rule e needs the eval titles. NIST titles are in the NIST case ids, and the CWE DEV titles
are in eval_gate/sections.jsonl, so those run in CI. ISO 27001 titles are never committed
(licence) and CWE TEST titles are in no tracked file, so that part reads data/processed
and skips when it is absent (CI).
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from compliance_mapper.config import SECTIONS_JSONL
from compliance_mapper.records import read_jsonl, read_sections
from compliance_mapper.restricted import FULL_TEXT_STANDARDS, RESTRICTED_STANDARDS
from compliance_mapper.splits import read_split_file, select_case_ids
from compliance_mapper.training_pairs import (
    CWE,
    EXCLUDED_STANDARDS,
    ISO,
    MANIFEST_FILE,
    NIST,
    PAIRS_FILE,
    TOPICS_FILE,
    LeakCheck,
    case_ids_in,
    case_section_texts,
    eval_titles,
    find_leaks,
    is_id_only,
    is_long_title,
    leak_checks,
    read_pairs,
    read_training_topics,
    select_validation_standards,
    split_case_id,
    title_check,
)

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "step6" / "data"
SPLIT_FILES = (REPO / "splits" / "nist-800-53-v5.json", REPO / "splits" / "pool-iso-27001-cwe.json")
EVAL_GATE_SECTIONS = REPO / "eval_gate" / "sections.jsonl"


@pytest.fixture(scope="module")
def pairs() -> list[dict[str, Any]]:
    """The committed pairs."""
    return read_pairs(DATA / PAIRS_FILE)


@pytest.fixture(scope="module")
def topics() -> list[dict[str, Any]]:
    """The committed topics with their training sections."""
    return read_training_topics(DATA / TOPICS_FILE)


@pytest.fixture(scope="module")
def manifest() -> dict[str, Any]:
    """The committed manifest."""
    loaded: dict[str, Any] = json.loads((DATA / MANIFEST_FILE).read_text(encoding="utf-8"))
    return loaded


@pytest.fixture(scope="module")
def case_ids() -> list[str]:
    """Every DEV and TEST case id of the NIST and ISO 27001 + CWE splits."""
    ids: set[str] = set()
    for path in SPLIT_FILES:
        ids |= select_case_ids(read_split_file(path), "all")
    return sorted(ids)


@pytest.fixture(scope="module")
def entries(
    pairs: list[dict[str, Any]], topics: list[dict[str, Any]]
) -> list[tuple[str, str, str]]:
    """(standard, section_id, text) of every anchor and every topic section."""
    found = {(p["standard"], p["section_id"], p["anchor"]) for p in pairs}
    found |= {(s["standard"], s["section_id"], s["text"]) for t in topics for s in t["sections"]}
    return sorted(found)


def leaks(entries: list[tuple[str, str, str]], checks: list[LeakCheck]) -> list[str]:
    """'<standard> <section_id>: rule <r>' for every entry whose id or text a check matches.

    Case ids are left out of the message: an ISO 27001 id can hold its licensed title.
    """
    found = []
    for standard, section_id, text in entries:
        for rule, _ in find_leaks([section_id, text], checks):
            found.append(f"{standard} {section_id}: rule {rule}")
    return found


def of_standard(case_ids: list[str], standard: str) -> list[str]:
    """The case ids of one eval standard."""
    return [c for c in case_ids if split_case_id(c)[0] == standard]


def test_the_split_files_give_the_expected_case_counts(case_ids: list[str]) -> None:
    """300 NIST and 209 ISO 27001 + CWE cases: a wrong file would make every check empty."""
    assert len(of_standard(case_ids, NIST)) == 300
    assert len(of_standard(case_ids, ISO)) + len(of_standard(case_ids, CWE)) == 209


def test_a_every_anchor_and_topic_section_is_from_a_training_standard(
    entries: list[tuple[str, str, str]], manifest: dict[str, Any]
) -> None:
    standards = {standard for standard, _, _ in entries}
    assert {NIST, ISO, CWE, "Cloud Controls Matrix", "ETSI"} == EXCLUDED_STANDARDS
    assert not standards & EXCLUDED_STANDARDS
    assert standards <= set(manifest["training_standards"])
    assert not set(manifest["training_standards"]) & EXCLUDED_STANDARDS


def test_the_committed_files_hold_only_full_text_standards(
    entries: list[tuple[str, str, str]], manifest: dict[str, Any]
) -> None:
    """Their text goes into a public repo: only standards on the allow-list may appear."""
    assert set(manifest["training_standards"]) <= FULL_TEXT_STANDARDS
    assert {standard for standard, _, _ in entries} <= FULL_TEXT_STANDARDS
    assert not {standard for standard, _, _ in entries} & RESTRICTED_STANDARDS


def test_b_no_case_id_anywhere_in_the_data_files(case_ids: list[str]) -> None:
    """Every file in step6/data/, read as raw text, holds no DEV or TEST case id."""
    # A raw-text check is complete only if no case id has a character JSON would escape.
    assert not [c for c in case_ids if '"' in c or "\\" in c or any(ord(ch) < 32 for ch in c)]
    files = sorted(DATA.iterdir())
    assert {p.name for p in files} >= {PAIRS_FILE, TOPICS_FILE, MANIFEST_FILE}
    for path in files:
        assert case_ids_in(path.read_text(encoding="utf-8"), case_ids) == [], path.name


def test_c_no_nist_control_id_or_id_title_string(
    entries: list[tuple[str, str, str]], case_ids: list[str]
) -> None:
    checks = [c for c in leak_checks(of_standard(case_ids, NIST), {}) if c.rule == "c"]
    assert len(checks) == 600  # two per NIST case
    assert leaks(entries, checks) == []


def test_d_no_cwe_id_of_an_eval_case(
    entries: list[tuple[str, str, str]], case_ids: list[str]
) -> None:
    checks = [c for c in leak_checks(of_standard(case_ids, CWE), {}) if c.rule == "d"]
    assert len(checks) == len(of_standard(case_ids, CWE)) > 0
    assert leaks(entries, checks) == []


def long_title_checks(titles: dict[str, str]) -> list[LeakCheck]:
    """A rule-e check for every title of 4 or more words."""
    return [title_check(c, t) for c, t in sorted(titles.items()) if is_long_title(t)]


def test_e_no_long_nist_title(entries: list[tuple[str, str, str]], case_ids: list[str]) -> None:
    checks = long_title_checks(eval_titles(of_standard(case_ids, NIST), {}))
    assert checks
    assert leaks(entries, checks) == []


def test_e_no_long_cwe_dev_title_from_the_eval_gate_fixture(
    entries: list[tuple[str, str, str]], case_ids: list[str]
) -> None:
    """The CWE DEV titles are committed in eval_gate/sections.jsonl; check those in CI."""
    cwe_ids = set(of_standard(case_ids, CWE))
    texts = {
        f"{CWE}:{row['section_id']}": row["section_text"]
        for row in read_jsonl(EVAL_GATE_SECTIONS)
        if row["standard_name"] == CWE and f"{CWE}:{row['section_id']}" in cwe_ids
    }
    assert texts, "eval_gate/sections.jsonl no longer holds CWE eval cases"
    checks = long_title_checks(eval_titles(sorted(texts), texts))
    assert checks
    assert leaks(entries, checks) == []


def test_e_f_no_long_iso_or_cwe_title_from_local_data(
    entries: list[tuple[str, str, str]], case_ids: list[str]
) -> None:
    """ISO 27001 titles (and CWE TEST titles) are only in data/processed: local check."""
    if not SECTIONS_JSONL.exists():
        pytest.skip(
            "data/processed/sections.jsonl is absent (CI): ISO 27001 titles are licence-"
            "restricted and never committed, and CWE TEST titles are in no tracked file, so "
            "rule e for them is checked only where the processed data exists"
        )
    wanted = of_standard(case_ids, ISO) + of_standard(case_ids, CWE)
    titles = eval_titles(wanted, case_section_texts(wanted, read_sections(SECTIONS_JSONL)))
    checks = long_title_checks(titles)
    assert len(checks) > 0
    assert leaks(entries, checks) == []


def test_the_manifest_hashes_match_the_data_files(manifest: dict[str, Any]) -> None:
    for name in (PAIRS_FILE, TOPICS_FILE):
        data = (DATA / name).read_bytes()
        entry = manifest["files"][name]
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], name
        assert len(data) == entry["bytes"], name
        assert len(data.decode("utf-8").splitlines()) == entry["lines"], name


def test_train_and_val_standards_are_disjoint(
    pairs: list[dict[str, Any]], manifest: dict[str, Any]
) -> None:
    train = {p["standard"] for p in pairs if p["split"] == "train"}
    val = {p["standard"] for p in pairs if p["split"] == "val"}
    assert train and val
    assert not train & val
    assert val == set(manifest["validation"]["standards"])
    assert {p["split"] for p in pairs} == {"train", "val"}


def test_the_validation_standards_follow_the_declared_rule(
    pairs: list[dict[str, Any]], manifest: dict[str, Any]
) -> None:
    """Recount pairs per training standard from pairs.jsonl and redo the seeded choice.

    Every training standard takes part in the walk, with 0 for one without pairs.
    """
    counts = dict.fromkeys(manifest["training_standards"], 0)
    for p in pairs:
        counts[p["standard"]] += 1
    assert counts == {n: r["pairs"] for n, r in manifest["per_standard"].items()}
    assert select_validation_standards(counts) == manifest["validation"]["standards"]


def test_pairs_are_well_formed_and_point_at_known_topics(
    pairs: list[dict[str, Any]], topics: list[dict[str, Any]]
) -> None:
    topic_ids = [t["cre_id"] for t in topics]
    assert topic_ids == sorted(set(topic_ids))
    keys = [(p["split"], p["standard"], p["section_id"], p["cre_id"]) for p in pairs]
    assert keys == sorted(set(keys))
    for p in pairs:
        assert p["anchor"].strip()
        assert p["cre_id"] in p["gold_cre_ids"]
        assert p["gold_cre_ids"] == sorted(set(p["gold_cre_ids"]))
        assert set(p["gold_cre_ids"]) <= set(topic_ids)


def test_dropped_sections_are_gone_everywhere(
    entries: list[tuple[str, str, str]], manifest: dict[str, Any]
) -> None:
    dropped = {(d["standard"], d["section_id"]) for d in manifest["drops"]["sections"]}
    assert not dropped & {(standard, section_id) for standard, section_id, _ in entries}


def test_no_committed_anchor_is_id_only(pairs: list[dict[str, Any]]) -> None:
    """An anchor that is only an id ("WSTG-ATHN-01") would teach id -> topic, not meaning."""
    assert [(p["standard"], p["section_id"]) for p in pairs if is_id_only(p["anchor"])] == []


def test_id_only_sections_stay_in_the_topic_texts_and_give_no_pair(
    pairs: list[dict[str, Any]], topics: list[dict[str, Any]], manifest: dict[str, Any]
) -> None:
    id_only = {(d["standard"], d["section_id"]) for d in manifest["anchor_drops"]["sections"]}
    assert id_only
    in_topics = {(s["standard"], s["section_id"]) for t in topics for s in t["sections"]}
    assert id_only <= in_topics
    assert not id_only & {(p["standard"], p["section_id"]) for p in pairs}


def normalised(text: str) -> str:
    """Lower case with runs of whitespace made single spaces, for substring checks."""
    return " ".join(text.split()).lower()


def test_no_licence_restricted_section_text_in_anchors_or_topic_sections(
    entries: list[tuple[str, str, str]],
) -> None:
    """Owner, 2026-12-05: the uploaded data holds no CCM, ETSI, ISO 27001 or PCI DSS text.

    Every such section text of 4 or more words (titles and PCI DSS requirements alike) is
    searched, case- and space-insensitively, in every anchor and topic-section text. Topic
    NAMES are OpenCRE's own text and are not checked (as in rule e). Local check: those
    texts are only in data/processed, never committed.
    """
    if not SECTIONS_JSONL.exists():
        pytest.skip(
            "data/processed/sections.jsonl is absent (CI): the restricted texts are never "
            "committed, so this check runs only where the processed data exists"
        )
    restricted = {"Cloud Controls Matrix", "ETSI", "ISO 27001", "PCI DSS"}
    texts = {
        normalised(s.section_text)
        for s in read_sections(SECTIONS_JSONL)
        if s.standard_name in restricted and len(s.section_text.split()) >= 4
    }
    assert len(texts) > 300  # PCI DSS alone has hundreds; an empty set would pass vacuously
    hits = [
        f"{standard} {section_id}"
        for standard, section_id, text in entries
        if any(t in normalised(text) for t in texts)
    ]
    assert hits == []


def word_runs(text: str, n: int = 8) -> set[str]:
    """Every run of n consecutive words of a text, normalised (for partial-copy checks)."""
    words = normalised(text).split()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def test_no_eight_word_run_of_a_licence_restricted_section_in_anchors_or_topic_sections(
    entries: list[tuple[str, str, str]],
) -> None:
    """No 8 consecutive words of any CCM, ETSI, ISO 27001 or PCI DSS section text appear.

    Catches partial copies of the long PCI DSS requirement texts, which the whole-text
    check above would miss. Topic names are not checked (OpenCRE's own text). Local only.
    """
    if not SECTIONS_JSONL.exists():
        pytest.skip(
            "data/processed/sections.jsonl is absent (CI): the restricted texts are never "
            "committed, so this check runs only where the processed data exists"
        )
    restricted = {"Cloud Controls Matrix", "ETSI", "ISO 27001", "PCI DSS"}
    runs: set[str] = set()
    for section in read_sections(SECTIONS_JSONL):
        if section.standard_name in restricted:
            runs |= word_runs(section.section_text)
    assert len(runs) > 1000  # PCI DSS's long texts give many; an empty set would pass vacuously
    hits = [f"{std} {sid}" for std, sid, text in entries if word_runs(text) & runs]
    assert hits == []
