"""Tests for building eval cases from the tiny fixture (docs/CONTRACTS.md section 3)."""

from pathlib import Path

import pytest

from compliance_mapper.eval_cases import (
    EvalCase,
    build_eval_cases,
    case_from_section,
    read_cases,
    write_cases,
)
from compliance_mapper.records import Link, Section, read_sections

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"


def fixture_sections() -> list[Section]:
    """Load the tiny fixture's sections."""
    return read_sections(FIXTURE / "sections.jsonl")


def make_section(section_id: str, text: str, links: list[Link]) -> Section:
    """Build a small Section for edge-case tests."""
    return Section(
        standard_name="STD",
        section_id=section_id,
        section_text=text,
        hyperlink=None,
        opencre_doc_id=f"STD:{section_id}",
        links=links,
    )


def test_eval_case_has_exactly_the_contract_fields() -> None:
    assert list(EvalCase.__dataclass_fields__) == [
        "case_id",
        "standard_name",
        "section_id",
        "query_text",
        "gold_cre_ids",
    ]


def test_asvs_cases_from_fixture() -> None:
    # The fixture has 3 ASVS sections, all with text and expert links -> 3 cases.
    # V7.1.1 links 300-001 and 200-002 -> gold is sorted: [200-002, 300-001].
    cases = build_eval_cases(fixture_sections(), "ASVS")
    assert [c.case_id for c in cases] == ["ASVS:V2.2.1", "ASVS:V6.1.1", "ASVS:V7.1.1"]
    assert cases[0] == EvalCase(
        case_id="ASVS:V2.2.1",
        standard_name="ASVS",
        section_id="V2.2.1",
        query_text="Verify that administrative logins require a one-time password as a "
        "second factor.",
        gold_cre_ids=["100-002"],
    )
    assert cases[2].gold_cre_ids == ["200-002", "300-001"]


def test_cwe_only_expert_links_are_gold() -> None:
    # CWE 308 has only an "Automatically linked to" link -> not a case.
    # CWE 311 has an expert link to 200-002 and an automatic one to 200-001 -> gold [200-002].
    # CWE 999 has no links -> not a case.
    cases = build_eval_cases(fixture_sections(), "CWE")
    assert [c.case_id for c in cases] == ["CWE:311"]
    assert cases[0].gold_cre_ids == ["200-002"]


def test_other_standards_never_leak_into_cases() -> None:
    cases = build_eval_cases(fixture_sections(), "NIST 800-53 v5")
    assert len(cases) == 3
    assert all(c.standard_name == "NIST 800-53 v5" for c in cases)


def test_unknown_standard_gives_no_cases() -> None:
    assert build_eval_cases(fixture_sections(), "No Such Standard") == []


def test_empty_or_blank_text_is_not_a_case() -> None:
    expert = [Link(cre_id="100-001", link_type="Linked To")]
    assert case_from_section(make_section("1", "", expert)) is None
    assert case_from_section(make_section("2", "   ", expert)) is None


def test_gold_is_sorted_and_unique() -> None:
    links = [
        Link(cre_id="300-001", link_type="Linked To"),
        Link(cre_id="100-001", link_type="Linked To"),
        Link(cre_id="300-001", link_type="Linked To"),
    ]
    case = case_from_section(make_section("1", "some text", links))
    assert case is not None
    assert case.gold_cre_ids == ["100-001", "300-001"]


def test_cases_are_sorted_by_case_id() -> None:
    expert = [Link(cre_id="100-001", link_type="Linked To")]
    sections = [make_section("b", "text b", expert), make_section("a", "text a", expert)]
    assert [c.case_id for c in build_eval_cases(sections, "STD")] == ["STD:a", "STD:b"]


def test_duplicate_case_id_is_rejected() -> None:
    expert = [Link(cre_id="100-001", link_type="Linked To")]
    sections = [make_section("a", "text 1", expert), make_section("a", "text 2", expert)]
    with pytest.raises(ValueError):
        build_eval_cases(sections, "STD")


def test_cases_round_trip_through_jsonl(tmp_path: Path) -> None:
    cases = build_eval_cases(fixture_sections(), "ASVS")
    path = tmp_path / "cases.jsonl"
    write_cases(path, cases)
    assert read_cases(path) == cases
    first_line = path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line.startswith('{"case_id": "ASVS:V2.2.1", "gold_cre_ids": ["100-002"]')
