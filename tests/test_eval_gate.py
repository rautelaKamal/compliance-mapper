"""Tests for the CI eval gate (compliance_mapper/eval_gate.py, scripts/eval_gate.py).

No model is downloaded: the end-to-end test builds the fixture from tests/fixtures/tiny,
makes the "committed" vectors and the reference with the FakeEmbedder, and runs the gate
on the throwaway databases of tests/conftest.py.
"""

import hashlib
import json
import random
import shutil
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from compliance_mapper import eval_gate as eval_gate_module
from compliance_mapper.embedding import FakeEmbedder
from compliance_mapper.eval_cases import EvalCase
from compliance_mapper.eval_gate import (
    GATE_COUNTS,
    METRIC,
    REFERENCE_FILE,
    SPLITS_DIR,
    SUBSET_SEED,
    GateRefusal,
    LookupEmbedder,
    build_gate_cases,
    changed_cases,
    check_dev_only,
    check_expected_revision,
    check_no_restricted_sections,
    check_no_test_sections,
    check_subset_rule,
    fixture_hashes,
    fixture_sections,
    gate_case_ids,
    gate_order_key,
    gate_passes,
    gate_threshold,
    read_json,
    select_gate_case_ids,
    split_case_ids,
    text_key,
    throwaway_database,
    tolerance_for,
    write_json,
)
from compliance_mapper.records import EXPERT_LINK, Link, Section
from compliance_mapper.restricted import is_restricted
from compliance_mapper.splits import SplitFile, split_to_json, standard_of
from scripts import eval_gate as cli

TINY = Path(__file__).parent / "fixtures" / "tiny"
NIST = "NIST 800-53 v5"
IA2 = f"{NIST}:IA-2 IDENTIFICATION AND AUTHENTICATION"
SC28 = f"{NIST}:SC-28 PROTECTION OF INFORMATION AT REST"
AU2 = f"{NIST}:AU-2 EVENT LOGGING"
TINY_COUNTS = {NIST: 2}
FAKE_MODEL: dict[str, Any] = {"id": "fake", "revision": "none", "device": "cpu", "dtype": "f32"}


def write_split(
    splits_dir: Path, name: str, standards: list[str], dev: list[str], test: list[str]
) -> None:
    """Write one split file in the committed format (only dev/test matter to the gate)."""
    split = SplitFile(
        name=name,
        standards=standards,
        status="official",
        seed=0,
        stratify_by="none",
        n_cases=len(dev) + len(test),
        dev=sorted(dev),
        test=sorted(test),
        per_stratum={},
    )
    splits_dir.mkdir(parents=True, exist_ok=True)
    (splits_dir / f"{name}.json").write_text(split_to_json(split), encoding="utf-8")


@pytest.fixture
def tiny_splits(tmp_path: Path) -> Path:
    """The tiny ASVS split plus a NIST split: IA-2 and SC-28 are DEV, AU-2 is TEST."""
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    shutil.copy(TINY / "splits" / "asvs.json", splits_dir / "asvs.json")
    write_split(splits_dir, "nist", [NIST], dev=[IA2, SC28], test=[AU2])
    return splits_dir


@pytest.fixture
def tiny_data(tmp_path: Path) -> Path:
    """A data folder like data/processed: the tiny topics/sections and two NIST statements."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    shutil.copy(TINY / "topics.jsonl", data_dir / "topics.jsonl")
    shutil.copy(TINY / "sections.jsonl", data_dir / "sections.jsonl")
    rows = [
        {"control_id": "ia-2", "statement": "Uniquely identify and authenticate users."},
        {"control_id": "sc-28", "statement": "Protect information at rest with encryption."},
    ]
    text = "".join(json.dumps(row) + "\n" for row in rows)
    (data_dir / "nist_statements.jsonl").write_text(text, encoding="utf-8")
    return data_dir


def section(
    standard: str, section_id: str, links: list[tuple[str, str]], text: str = "t"
) -> Section:
    """A small Section for unit tests."""
    return Section(standard, section_id, text, None, "doc", [Link(c, t) for c, t in links])


# --- pass/fail logic ------------------------------------------------------------------


def test_tolerance_is_one_case_worth() -> None:
    assert tolerance_for(100) == 0.01
    assert tolerance_for(2) == 0.5
    with pytest.raises(ValueError):
        tolerance_for(0)


def test_threshold_is_rounded_so_a_value_on_the_line_passes() -> None:
    assert 0.13 - 0.01 > 0.12  # the float error the rounding removes (0.12000000000000001)
    assert not 0.12 >= 0.13 - 0.01  # without rounding, a value on the line would fail
    threshold = gate_threshold(0.13, 0.01)
    assert threshold == 0.12
    assert gate_passes(0.12, threshold)
    assert gate_passes(0.45, threshold)
    assert gate_passes(0.119998, threshold)  # within ROUNDING_SLACK (2e-6)
    assert not gate_passes(0.119997, threshold)


def test_a_drop_of_two_cases_fails_and_one_case_passes() -> None:
    reference, tolerance = 0.40, tolerance_for(100)
    threshold = gate_threshold(reference, tolerance)
    assert gate_passes(0.39, threshold)
    assert not gate_passes(0.38, threshold)


def test_changed_cases_lists_only_cases_whose_recall_moved() -> None:
    before = [
        {"case_id": "a", METRIC: 1.0, "first_hit_rank": 2},
        {"case_id": "b", METRIC: 0.0, "first_hit_rank": None},
    ]
    after = [
        {"case_id": "a", METRIC: 0.0, "first_hit_rank": 7},
        {"case_id": "b", METRIC: 0.0, "first_hit_rank": None},
    ]
    assert changed_cases(before, after) == ["a: recall@5 1.0 -> 0.0 (first hit rank 2 -> 7)"]


def test_losing_exactly_one_case_passes_and_more_fails_for_every_82_case_reference() -> None:
    """For every reference sum in steps of 1/6 case (recall@5 per case is 0, 1/k or 1),
    a loss of exactly one case passes and a loss of 1.01 cases fails, despite rounding."""
    n = 82
    for k in range(6, n * 6 + 1):
        total = k / 6
        reference = round(total / n, 6)
        threshold = gate_threshold(reference, tolerance_for(n))
        assert gate_passes(round((total - 1) / n, 6), threshold), total
        assert not gate_passes(round((total - 1.01) / n, 6), threshold), total


def test_verdict_prints_measured_reference_threshold_and_result() -> None:
    measured = {
        "value": 0.38,
        "per_standard": {NIST: {"n_cases": 100, METRIC: 0.38}},
        "retriever": {"method": "hybrid"},
        "cases": [{}] * 100,
    }
    reference = {
        "value": 0.40,
        "tolerance": 0.01,
        "date": "2026-12-03",
        "model": {"id": "BAAI/bge-m3", "revision": "5617a9f6", "device": "cpu", "dtype": "f"},
        "per_standard": {NIST: {METRIC: 0.40}},
        "retriever": {"method": "hybrid"},
    }
    text = "\n".join(cli.verdict_lines(measured, reference, 0.39, passed=False))
    for expected in ("measured   0.3800", "reference  0.4000", "threshold  0.3900", "FAIL"):
        assert expected in text


# --- subset rule ----------------------------------------------------------------------


def test_order_key_is_sha256_of_seed_and_case_id() -> None:
    expected = hashlib.sha256(f"{SUBSET_SEED}:CWE:79".encode()).hexdigest()
    assert gate_order_key("CWE:79") == expected


def test_subset_rule_is_deterministic_and_ignores_input_order() -> None:
    dev = [f"CWE:{i}" for i in range(40)] + [f"ISO 27001:5.{i}" for i in range(10)]
    first = select_gate_case_ids(dev, "CWE", 7)
    shuffled = list(dev)
    random.Random(1).shuffle(shuffled)
    assert select_gate_case_ids(shuffled, "CWE", 7) == first
    assert len(first) == 7 and first == sorted(first)
    assert all(case_id.startswith("CWE:") for case_id in first)
    ranked = sorted((c for c in dev if c.startswith("CWE:")), key=gate_order_key)
    assert first == sorted(ranked[:7])


def test_subset_rule_refuses_when_a_standard_has_too_few_dev_cases() -> None:
    with pytest.raises(ValueError):
        select_gate_case_ids(["CWE:1", "CWE:2"], "CWE", 3)


def test_real_splits_give_82_dev_cases_in_the_stated_counts() -> None:
    """NIST 59 + CWE 23; no ISO 27001 case (its text may not be committed)."""
    ids = gate_case_ids(SPLITS_DIR, GATE_COUNTS)
    assert len(ids) == sum(GATE_COUNTS.values()) == 82
    assert not any(is_restricted(standard_of(case_id)) for case_id in ids)
    assert ids == gate_case_ids(SPLITS_DIR, GATE_COUNTS)
    assert set(ids) <= split_case_ids(SPLITS_DIR, "dev")
    assert not set(ids) & split_case_ids(SPLITS_DIR, "test")
    for standard, n in GATE_COUNTS.items():
        assert sum(1 for case_id in ids if case_id.startswith(f"{standard}:")) == n


# --- DEV only, no TEST-half data -----------------------------------------------------


def test_dev_cases_are_accepted(tiny_splits: Path) -> None:
    check_dev_only([IA2, SC28], tiny_splits)


def test_a_test_half_case_is_refused(tiny_splits: Path) -> None:
    with pytest.raises(GateRefusal, match="1 are TEST-half cases"):
        check_dev_only([IA2, AU2], tiny_splits)


def test_a_case_in_no_split_is_refused(tiny_splits: Path) -> None:
    with pytest.raises(GateRefusal, match="1 are in no split file"):
        check_dev_only(["CWE:311"], tiny_splits)


def test_a_hand_picked_subset_is_refused(tiny_splits: Path) -> None:
    check_subset_rule([IA2, SC28], tiny_splits, TINY_COUNTS)
    with pytest.raises(GateRefusal, match="subset rule"):
        check_subset_rule([IA2], tiny_splits, TINY_COUNTS)


def test_fixture_sections_drop_test_half_unlinked_and_automatic(tiny_splits: Path) -> None:
    sections = [
        section(NIST, "IA-2 IDENTIFICATION AND AUTHENTICATION", [("1", EXPERT_LINK)]),
        section(NIST, "AU-2 EVENT LOGGING", [("1", EXPERT_LINK)]),  # TEST half
        section("CWE", "308", [("1", "Automatically linked to")]),  # no expert link
        section("CWE", "311", [("2", EXPERT_LINK), ("3", "Automatically linked to")]),
        section("CWE", "1", [("2", EXPERT_LINK)], text="  "),  # no text
    ]
    kept = fixture_sections(sections, split_case_ids(tiny_splits, "test"))
    assert [s.section_id for s in kept] == ["311", "IA-2 IDENTIFICATION AND AUTHENTICATION"]
    assert kept[0].links == [Link("2", EXPERT_LINK)]
    assert all(s.opencre_doc_id == "" for s in kept)
    check_no_test_sections(kept, tiny_splits)
    with pytest.raises(GateRefusal, match="TEST-half"):
        check_no_test_sections(sections, tiny_splits)


def test_fixture_sections_drop_every_restricted_standard(tiny_splits: Path) -> None:
    """ISO 27001, Cloud Controls Matrix and ETSI sections never reach the fixture."""
    sections = [
        section(NIST, "IA-2 IDENTIFICATION AND AUTHENTICATION", [("1", EXPERT_LINK)]),
        section("ISO 27001", "5.15", [("1", EXPERT_LINK)]),
        section("Cloud Controls Matrix", "IAM-01", [("1", EXPERT_LINK)]),
        section("ETSI", "6.2.2 Example", [("1", EXPERT_LINK)]),
    ]
    kept = fixture_sections(sections, split_case_ids(tiny_splits, "test"))
    assert [s.standard_name for s in kept] == [NIST]
    check_no_restricted_sections(kept)
    with pytest.raises(GateRefusal, match="3 section"):
        check_no_restricted_sections(sections)


def test_nist_gate_cases_use_title_plus_statement() -> None:
    sections = [section(NIST, "IA-2 IDENTIFICATION", [("1", EXPERT_LINK)], "IA-2 IDENTIFICATION")]
    cases = build_gate_cases(sections, [f"{NIST}:IA-2 IDENTIFICATION"], {"ia-2": "Identify."})
    assert cases[0].query_text == "IA-2 IDENTIFICATION\nIdentify."
    with pytest.raises(ValueError):
        build_gate_cases(sections, [f"{NIST}:IA-9"], {})


# --- committed vectors and the model pin ----------------------------------------------


def test_lookup_embedder_returns_stored_vectors_and_refuses_unknown_text() -> None:
    texts = ["alpha topic", "beta topic"]
    matrix = FakeEmbedder().embed(texts)
    lookup = LookupEmbedder([text_key(t) for t in texts], matrix)
    assert np.array_equal(lookup.embed(["beta topic", "alpha topic"]), matrix[[1, 0]])
    assert lookup.embed([]).shape == (0, lookup.dim)
    with pytest.raises(GateRefusal, match="no committed vector"):
        lookup.embed(["alpha topic changed"])


def test_another_model_revision_is_refused() -> None:
    check_expected_revision(None)
    with pytest.raises(GateRefusal):
        check_expected_revision("0" * 40)


def test_check_refuses_without_offline_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    assert cli.main(["check", "--gate-dir", str(tmp_path)]) == 2


def test_check_refuses_without_a_reference_before_touching_a_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    # An unreachable server: the refusal must come before any database is opened.
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@127.0.0.1:1/none")
    assert cli.main(["check", "--gate-dir", str(tmp_path)]) == 2


# --- database: throwaway database and the end-to-end gate -----------------------------


@pytest.mark.db
def test_throwaway_database_is_created_and_dropped(server_url: str) -> None:
    with throwaway_database(server_url) as url, psycopg.connect(url) as conn:
        name = conn.execute("SELECT current_database()").fetchone()
        assert name is not None and str(name[0]).startswith("eval_gate_")
    admin = make_conninfo(server_url, dbname="postgres")
    with psycopg.connect(admin) as conn:
        row = conn.execute("SELECT count(*) FROM pg_database WHERE datname = %s", (name[0],))
        found = row.fetchone()
        assert found is not None and found[0] == 0


def build_tiny_gate(
    tiny_data: Path, tiny_splits: Path, gate_dir: Path, db_url: str
) -> dict[str, Any]:
    """Build the fixture and the fake-embedder reference for the tiny data; return it."""
    manifest = cli.run_build_fixture(tiny_data, tiny_splits, gate_dir, TINY_COUNTS, "2026-12-03")
    assert manifest["cases_per_standard"] == {NIST: 2}
    return cli.run_build_reference(
        gate_dir, tiny_splits, db_url, FakeEmbedder, FAKE_MODEL, TINY_COUNTS, "2026-12-03"
    )


def check(gate_dir: Path, splits_dir: Path, db_url: str, model: dict[str, Any]) -> int:
    """Run the gate's checks and measurement with the fake embedder for queries."""
    inputs = cli.load_checked_inputs(gate_dir, splits_dir, model, TINY_COUNTS)
    return cli.run_check(inputs, db_url, FakeEmbedder)


@pytest.mark.db
def test_end_to_end_gate_passes_on_its_own_reference(
    tiny_data: Path, tiny_splits: Path, tmp_path: Path, empty_db_url: str
) -> None:
    gate_dir = tmp_path / "eval_gate"
    reference = build_tiny_gate(tiny_data, tiny_splits, gate_dir, empty_db_url)
    assert reference["n_cases"] == 2 and reference["tolerance"] == 0.5
    assert [row["case_id"] for row in reference["cases"]] == [IA2, SC28]
    assert reference["retriever"]["fulltext_query"] == "title"
    assert reference["model"] == FAKE_MODEL
    # No TEST-half data anywhere in the fixture: AU-2 (TEST) and the ASVS TEST sections.
    for name in ("sections.jsonl", "cases.jsonl"):
        text = (gate_dir / name).read_text(encoding="utf-8")
        assert "AU-2" not in text and "V2.2.1" not in text and "V7.1.1" not in text
    cases = [json.loads(line) for line in (gate_dir / "cases.jsonl").read_text().splitlines()]
    assert cases[0]["query_text"].endswith("\nUniquely identify and authenticate users.")
    code = check(gate_dir, tiny_splits, empty_db_url, FAKE_MODEL)
    assert code == 0


@pytest.mark.db
def test_end_to_end_gate_fails_when_recall_drops(
    tiny_data: Path,
    tiny_splits: Path,
    tmp_path: Path,
    empty_db_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate_dir = tmp_path / "eval_gate"
    reference = build_tiny_gate(tiny_data, tiny_splits, gate_dir, empty_db_url)
    assert reference["value"] == 1.0

    # A code regression: the search the gate builds now finds nothing.
    def broken_search(*_args: object) -> Callable[[str, int, str], list[tuple[str, float]]]:
        """A stand-in for make_hybrid_search whose search returns no topics."""
        return lambda _query, _k, _standard: []

    monkeypatch.setattr(eval_gate_module, "make_hybrid_search", broken_search)
    assert check(gate_dir, tiny_splits, empty_db_url, FAKE_MODEL) == 1

    # The reference only moves through build-reference: a higher stored value also fails.
    monkeypatch.undo()
    assert check(gate_dir, tiny_splits, empty_db_url, FAKE_MODEL) == 0
    reference["value"] += 0.6
    write_json(gate_dir / REFERENCE_FILE, reference)
    assert check(gate_dir, tiny_splits, empty_db_url, FAKE_MODEL) == 1


@pytest.mark.db
def test_end_to_end_gate_refuses_a_changed_fixture_or_model(
    tiny_data: Path, tiny_splits: Path, tmp_path: Path, empty_db_url: str
) -> None:
    gate_dir = tmp_path / "eval_gate"
    build_tiny_gate(tiny_data, tiny_splits, gate_dir, empty_db_url)
    other_model = {**FAKE_MODEL, "revision": "other"}
    with pytest.raises(GateRefusal, match="made with"):
        check(gate_dir, tiny_splits, empty_db_url, other_model)
    cases_path = gate_dir / "cases.jsonl"
    cases_path.write_text(cases_path.read_text() + "\n", encoding="utf-8")
    with pytest.raises(GateRefusal, match="cases.jsonl differs"):
        check(gate_dir, tiny_splits, empty_db_url, FAKE_MODEL)


@pytest.mark.db
def test_end_to_end_gate_refuses_test_half_cases_even_with_matching_hashes(
    tiny_data: Path, tiny_splits: Path, tmp_path: Path, empty_db_url: str
) -> None:
    gate_dir = tmp_path / "eval_gate"
    build_tiny_gate(tiny_data, tiny_splits, gate_dir, empty_db_url)
    # Someone swaps a DEV case for the TEST case AU-2 and updates the recorded hashes.
    au2 = EvalCase(AU2, NIST, AU2.split(":", 1)[1], "AU-2 EVENT LOGGING", ["300-001"])
    rows = [json.loads(line) for line in (gate_dir / "cases.jsonl").read_text().splitlines()]
    rows[-1] = asdict(au2)
    (gate_dir / "cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    reference = read_json(gate_dir / REFERENCE_FILE)
    reference["fixture_sha256"] = fixture_hashes(gate_dir)
    write_json(gate_dir / REFERENCE_FILE, reference)
    with pytest.raises(GateRefusal, match="1 are TEST-half cases"):
        check(gate_dir, tiny_splits, empty_db_url, FAKE_MODEL)


@pytest.mark.db
def test_build_fixture_refuses_to_overwrite_a_reference(
    tiny_data: Path, tiny_splits: Path, tmp_path: Path, empty_db_url: str
) -> None:
    gate_dir = tmp_path / "eval_gate"
    build_tiny_gate(tiny_data, tiny_splits, gate_dir, empty_db_url)
    with pytest.raises(GateRefusal, match="exists"):
        cli.run_build_fixture(tiny_data, tiny_splits, gate_dir, TINY_COUNTS, "2026-12-03")
