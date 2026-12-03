"""Tests for compliance_mapper/restricted.py: what committed files and the service may show."""

import json
from pathlib import Path

from compliance_mapper.restricted import (
    FULL_TEXT_STANDARDS,
    MAX_TITLE_CHARS,
    OMITTED,
    RESTRICTED_STANDARDS,
    TITLE_TEXT_STANDARDS,
    is_restricted,
    public_id,
    public_text,
    shown_id,
    shown_text,
)


def test_the_three_restricted_standards_and_no_others() -> None:
    """ISO 27001, Cloud Controls Matrix and ETSI are restricted; NIST, CWE and ASVS are not."""
    for name in ("ISO 27001", "Cloud Controls Matrix", "ETSI"):
        assert is_restricted(name)
    for name in ("NIST 800-53 v5", "CWE", "ASVS"):
        assert not is_restricted(name)


def test_public_text_hides_only_restricted_text() -> None:
    """A restricted standard's text becomes OMITTED; any other text is kept as it is."""
    assert public_text("ISO 27001", "Some control title") == OMITTED
    assert public_text("CWE", "Missing Encryption") == "Missing Encryption"


def test_public_id_keeps_the_plain_id_and_hides_a_title_inside_it() -> None:
    """ "5.10 <title>" keeps "5.10"; a plain id or another standard's id is unchanged."""
    assert public_id("ISO 27001", "5.10 Some control title") == f"5.10 {OMITTED}"
    assert public_id("ISO 27001", "5.13") == "5.13"
    assert public_id("ETSI", "6.2.2 Some clause") == f"6.2.2 {OMITTED}"
    assert public_id("NIST 800-53 v5", "AC-2 ACCOUNT MANAGEMENT") == "AC-2 ACCOUNT MANAGEMENT"


def test_no_restricted_standard_and_not_pci_dss_is_on_the_full_text_allow_list() -> None:
    """ISO 27001, Cloud Controls Matrix, ETSI and PCI DSS never show full text."""
    assert not FULL_TEXT_STANDARDS & (RESTRICTED_STANDARDS | {"PCI DSS"})
    assert not FULL_TEXT_STANDARDS & TITLE_TEXT_STANDARDS


def test_shown_text_gives_full_text_only_for_allow_listed_standards() -> None:
    """NIST and ASVS show their text; PCI DSS and an unknown standard show the marker."""
    long_text = "Made-up requirement text. " * 20
    assert shown_text("NIST 800-53 v5", long_text) == long_text
    assert shown_text("ASVS", "Verify a made-up requirement.") == "Verify a made-up requirement."
    assert shown_text("PCI DSS", long_text) == OMITTED
    assert shown_text("PCI DSS", "Short made-up text") == OMITTED
    assert shown_text("Some Future Standard", "Made-up text") == OMITTED


def test_shown_text_keeps_a_title_but_never_a_long_text_of_title_only_standards() -> None:
    """ISO 27001, CCM and ETSI show a title; a text longer than a title is hidden."""
    for name in ("ISO 27001", "Cloud Controls Matrix", "ETSI"):
        assert shown_text(name, "Made-up control title") == "Made-up control title"
        assert shown_text(name, "x" * MAX_TITLE_CHARS) == "x" * MAX_TITLE_CHARS
        assert shown_text(name, "x" * (MAX_TITLE_CHARS + 1)) == OMITTED


def test_shown_id_cuts_a_hidden_text_out_of_a_collided_id() -> None:
    """A "<id> <text>" id loses the text when the text is hidden, and keeps it otherwise."""
    text = "A made-up requirement standing in for a full PCI DSS text."
    assert shown_id("PCI DSS", f"9.9.8 {text}", text) == "9.9.8"
    long_title = "x" * (MAX_TITLE_CHARS + 1)
    assert shown_id("ISO 27001", f"5.10 {long_title}", long_title) == "5.10"
    assert shown_id("ISO 27001", "5.10 Made-up title", "Made-up title") == "5.10 Made-up title"
    assert shown_id("ASVS", "V1.1.1 Made-up text", "Made-up text") == "V1.1.1 Made-up text"
    assert shown_id("PCI DSS", "9.9.8", text) == "9.9.8"


def test_every_standard_of_the_eval_gate_fixture_is_on_the_allow_list() -> None:
    """A misspelt allow-list name would silently hide a standard; the fixture's names guard it."""
    path = Path(__file__).parent.parent / "eval_gate" / "sections.jsonl"
    names = {json.loads(line)["standard_name"] for line in path.read_text().splitlines()}
    assert names <= FULL_TEXT_STANDARDS
