"""Official NIST SP 800-53 Rev 5 control statements, from the OSCAL catalog.

OpenCRE only gives NIST controls as titles ("AC-1 POLICY AND PROCEDURES"). The official
OSCAL catalog (usnistgov/oscal-content on GitHub, public domain / CC0) holds each
control's full statement. We use it ONLY to build realistic query text for NIST eval
cases. It is never loaded into the database and never becomes topic text, so it cannot
leak into the search index (checked by compliance_mapper.index_check).

Rendering follows the printed NIST publication: a parameter becomes
"[Assignment: organization-defined <label>]" or "[Selection (one or more): a; b]",
and nested items keep their labels ("a.", "1.", "(a)").
"""

import re
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

from compliance_mapper.eval_cases import EvalCase
from compliance_mapper.records import read_jsonl

# Pinned source: the commit of usnistgov/oscal-content we fetched (see docs/opencre-data.md).
OSCAL_REPO = "usnistgov/oscal-content"
OSCAL_COMMIT = "5006f18c8047643eaa70e35dd0d20a58bcc41856"
OSCAL_PATH = "nist.gov/SP800-53/rev5/json/NIST_SP-800-53_rev5_catalog.json"

INSERT_PARAM = re.compile(r"\{\{\s*insert:\s*param,\s*([^\s}]+)\s*\}\}")
NIST_ID = re.compile(r"^([A-Z]{2})-(\d+)(?:\((\d+)\))?")


def catalog_url(commit: str = OSCAL_COMMIT) -> str:
    """Raw GitHub URL of the catalog JSON at one exact commit (so the source never moves)."""
    return f"https://raw.githubusercontent.com/{OSCAL_REPO}/{commit}/{OSCAL_PATH}"


def oscal_control_id(section_id: str) -> str | None:
    """Turn our NIST section id into an OSCAL control id, or None if it has no NIST id.

    'AC-1 POLICY AND PROCEDURES' -> 'ac-1'; 'SC-23(1)' -> 'sc-23.1' (an enhancement).
    """
    match = NIST_ID.match(section_id)
    if match is None:
        return None
    family, number, enhancement = match.groups()
    base = f"{family.lower()}-{int(number)}"
    return f"{base}.{int(enhancement)}" if enhancement else base


def iter_controls(catalog: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield every control and control enhancement in the catalog (any depth)."""
    todo = [c for group in catalog["catalog"]["groups"] for c in group.get("controls", [])]
    while todo:
        control = todo.pop(0)
        yield control
        todo.extend(control.get("controls", []))


def all_params(catalog: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map every parameter id in the catalog to its definition (ids are unique catalog-wide)."""
    return {p["id"]: p for c in iter_controls(catalog) for p in c.get("params", [])}


def is_withdrawn(control: dict[str, Any]) -> bool:
    """True if the control has status 'withdrawn' (withdrawn controls have no statement)."""
    return any(
        p["name"] == "status" and p["value"] == "withdrawn" for p in control.get("props", [])
    )


def render_param(param: dict[str, Any], params: dict[str, dict[str, Any]]) -> str:
    """Write a parameter the way the printed standard does.

    A labelled parameter -> '[Assignment: organization-defined personnel or roles]'.
    A choice -> '[Selection (one or more): a; b]' ('one or more' only when the catalog
    says so). Choices may themselves contain parameters, which are rendered too.
    """
    if "select" in param:
        select = param["select"]
        how = " (one or more)" if select.get("how-many") == "one-or-more" else ""
        choices = "; ".join(render_prose(c, params) for c in select.get("choice", []))
        return f"[Selection{how}: {choices}]"
    label = param.get("label", param["id"])
    if not label.startswith("organization-defined"):
        label = f"organization-defined {label}"
    return f"[Assignment: {label}]"


def render_prose(text: str, params: dict[str, dict[str, Any]]) -> str:
    """Replace every '{{ insert: param, id }}' in a prose string with its rendered text.

    An id missing from the catalog is left as '[id]' so it shows up rather than vanishing.
    """

    def replace(match: re.Match[str]) -> str:
        param = params.get(match.group(1))
        return render_param(param, params) if param else f"[{match.group(1)}]"

    return INSERT_PARAM.sub(replace, text)


def part_label(part: dict[str, Any]) -> str:
    """Return an item's label ('a.', '1.', '(a)'), or '' if it has none."""
    return next((p["value"] for p in part.get("props", []) if p["name"] == "label"), "")


def render_items(part: dict[str, Any], params: dict[str, dict[str, Any]]) -> list[str]:
    """Return one line per prose item in a statement part, depth first, labels kept."""
    lines: list[str] = []
    if part.get("prose"):
        label = part_label(part)
        prose = render_prose(part["prose"], params)
        lines.append(f"{label} {prose}" if label else prose)
    for child in part.get("parts", []):
        if child.get("name") == "item":
            lines.extend(render_items(child, params))
    return lines


def statement_text(control: dict[str, Any], params: dict[str, dict[str, Any]]) -> str:
    """Return a control's full statement as text (one item per line), or '' if none.

    Only the 'statement' part is used: not the guidance ('discussion') or assessment
    parts, because the statement is the requirement itself.
    """
    lines: list[str] = []
    for part in control.get("parts", []):
        if part.get("name") == "statement":
            lines.extend(render_items(part, params))
    return "\n".join(lines)


def statements_by_control(catalog: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one row per control: id, title, withdrawn flag and statement text.

    Sorted by control id so the output file is deterministic.
    """
    params = all_params(catalog)
    rows = [
        {
            "control_id": c["id"],
            "title": c["title"],
            "withdrawn": is_withdrawn(c),
            "statement": statement_text(c, params),
        }
        for c in iter_controls(catalog)
    ]
    return sorted(rows, key=lambda r: r["control_id"])


def read_statements(path: Path) -> dict[str, str]:
    """Read data/processed/nist_statements.jsonl into {control_id: statement text}."""
    return {row["control_id"]: row["statement"] for row in read_jsonl(path)}


def title_plus_statement(case: EvalCase, statements: dict[str, str]) -> EvalCase:
    """Return the same case with query text = OpenCRE title, a newline, the official statement.

    Raises ValueError if the case has no NIST control id or no statement, rather than
    quietly falling back to the title (that would mix two query types in one run).
    """
    control_id = oscal_control_id(case.section_id)
    statement = statements.get(control_id, "") if control_id else ""
    if not statement:
        raise ValueError(f"no OSCAL statement for {case.case_id!r} (control id {control_id})")
    return replace(case, query_text=f"{case.query_text}\n{statement}")
