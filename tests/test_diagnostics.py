"""Tests for the diagnostic case groups."""

from compliance_mapper.diagnostics import is_policy_case


def test_policy_cases_match_any_letter_case() -> None:
    assert is_policy_case("SI-1 Policy and Procedures")
    assert is_policy_case("AC-1 POLICY AND PROCEDURES")  # all-capitals OpenCRE title
    assert not is_policy_case("AC-10 CONCURRENT SESSION CONTROL")
    assert not is_policy_case("AC-11 Policy and Procedures")  # only the -1 controls
    assert not is_policy_case("SC-23(1)")
