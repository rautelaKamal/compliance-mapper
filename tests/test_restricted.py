"""Tests for compliance_mapper/restricted.py (what generated, committed files may show)."""

from compliance_mapper.restricted import OMITTED, is_restricted, public_id, public_text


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
