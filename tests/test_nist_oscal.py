"""Tests for reading NIST statements out of an OSCAL catalog, on a hand-made tiny catalog."""

from typing import Any

import pytest

from compliance_mapper.eval_cases import EvalCase
from compliance_mapper.nist_oscal import (
    catalog_url,
    oscal_control_id,
    statements_by_control,
    title_plus_statement,
)

PROSE_WITH_PARAM = "Uniquely identify users for {{ insert: param, ia-2_prm_1 }}:"

TINY_CATALOG: dict[str, Any] = {
    "catalog": {
        "groups": [
            {
                "id": "ia",
                "controls": [
                    {
                        "id": "ia-2",
                        "title": "Identification and Authentication",
                        "params": [
                            {"id": "ia-2_prm_1", "label": "privileged accounts"},
                            {
                                "id": "ia-2_prm_2",
                                "select": {"how-many": "one-or-more", "choice": ["a", "b"]},
                            },
                        ],
                        "parts": [
                            {
                                "name": "statement",
                                "prose": PROSE_WITH_PARAM,
                                "parts": [
                                    {
                                        "name": "item",
                                        "props": [{"name": "label", "value": "a."}],
                                        "prose": "Use {{ insert: param, ia-2_prm_2 }} factors.",
                                    }
                                ],
                            },
                            {"name": "guidance", "prose": "Not part of the statement."},
                        ],
                        "controls": [
                            {
                                "id": "ia-2.1",
                                "title": "Multi-factor Authentication",
                                "parts": [{"name": "statement", "prose": "Require MFA."}],
                            }
                        ],
                    },
                    {
                        "id": "ia-3",
                        "title": "Withdrawn One",
                        "props": [{"name": "status", "value": "withdrawn"}],
                    },
                ],
            }
        ]
    }
}


def test_control_id_from_our_section_ids() -> None:
    assert oscal_control_id("AC-1 POLICY AND PROCEDURES") == "ac-1"
    assert oscal_control_id("SC-23(1)") == "sc-23.1"
    assert oscal_control_id("AC-02 Leading Zero") == "ac-2"
    assert oscal_control_id("Not a NIST id") is None


def test_statements_render_params_items_and_skip_guidance() -> None:
    rows = {r["control_id"]: r for r in statements_by_control(TINY_CATALOG)}
    assert rows["ia-2"]["statement"] == (
        "Uniquely identify users for [Assignment: organization-defined privileged accounts]:\n"
        "a. Use [Selection (one or more): a; b] factors."
    )
    assert rows["ia-2.1"]["statement"] == "Require MFA."  # enhancements are included
    assert rows["ia-3"]["withdrawn"] is True
    assert rows["ia-3"]["statement"] == ""


def test_title_plus_statement_joins_by_control_id_and_refuses_missing() -> None:
    case = EvalCase("NIST:IA-2 X", "NIST 800-53 v5", "IA-2 X", "IA-2 X", ["100-001"])
    joined = title_plus_statement(case, {"ia-2": "Do the thing."})
    assert joined.query_text == "IA-2 X\nDo the thing."
    assert joined.gold_cre_ids == case.gold_cre_ids
    with pytest.raises(ValueError):
        title_plus_statement(case, {})


def test_catalog_url_is_pinned_to_a_commit() -> None:
    assert "/main/" not in catalog_url()
    assert catalog_url("abc123").startswith(
        "https://raw.githubusercontent.com/usnistgov/oscal-content/abc123/"
    )
