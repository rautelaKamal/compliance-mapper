"""Build the test set: one eval case per expert-linked section of the held-out standard.

Format and rules are in docs/CONTRACTS.md section 3. The answer key is the expert links
only ("Linked To"); machine-made "Automatically linked to" links never become gold.
"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from compliance_mapper.records import Section, read_jsonl, write_jsonl


@dataclass(frozen=True)
class EvalCase:
    """One test question: a section's text, and the topics experts linked it to."""

    case_id: str
    standard_name: str
    section_id: str
    query_text: str
    gold_cre_ids: list[str]


def case_from_section(section: Section) -> EvalCase | None:
    """Return the eval case for one section, or None if the section cannot be a case.

    A section is skipped when its text is empty (nothing to search with) or when it has
    no expert link (no answer key). Whitespace-only text counts as empty.
    """
    gold = section.expert_cre_ids()
    if not section.section_text.strip() or not gold:
        return None
    return EvalCase(
        case_id=f"{section.standard_name}:{section.section_id}",
        standard_name=section.standard_name,
        section_id=section.section_id,
        query_text=section.section_text,
        gold_cre_ids=gold,
    )


def build_eval_cases(sections: Iterable[Section], standard_name: str) -> list[EvalCase]:
    """Return the eval cases for one standard, sorted by case_id.

    Only sections of standard_name are considered. Raises ValueError if two sections give
    the same case_id, because section ids must be unique within a standard and a duplicate
    would count one question twice.
    """
    cases: list[EvalCase] = []
    for section in sections:
        if section.standard_name != standard_name:
            continue
        case = case_from_section(section)
        if case is not None:
            cases.append(case)
    cases.sort(key=lambda case: case.case_id)
    case_ids = [case.case_id for case in cases]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError(f"duplicate case_id in standard {standard_name!r}")
    return cases


def case_to_dict(case: EvalCase) -> dict[str, Any]:
    """Turn an EvalCase into a plain dict (one JSONL row)."""
    return asdict(case)


def case_from_dict(row: dict[str, Any]) -> EvalCase:
    """Build an EvalCase from one JSONL row."""
    return EvalCase(
        case_id=row["case_id"],
        standard_name=row["standard_name"],
        section_id=row["section_id"],
        query_text=row["query_text"],
        gold_cre_ids=list(row["gold_cre_ids"]),
    )


def write_cases(path: Path, cases: Iterable[EvalCase]) -> None:
    """Write eval cases as JSONL (sorted keys), so the same cases always give the same bytes."""
    write_jsonl(path, (case_to_dict(case) for case in cases))


def read_cases(path: Path) -> list[EvalCase]:
    """Read eval cases back from a JSONL file written by write_cases."""
    return [case_from_dict(row) for row in read_jsonl(path)]
