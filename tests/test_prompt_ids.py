"""Stripping standards' section/control ids from the verifier prompt (prompt only)."""

import re

import pytest

from compliance_mapper import prompt_ids, verifier
from compliance_mapper.prompt_ids import only_ids_removed, strip_ids, strip_line
from compliance_mapper.verifier import build_prompt, prompt_template_sha


@pytest.mark.parametrize(
    ("line", "kind"),
    [
        ("5.1.2.2", "nist-800-63 section"),
        ("7.1", "nist-800-63 section"),
        ("A.3", "nist-800-63 section"),
        ("C6", "proactive control"),
        ("C10", "proactive control"),
        ("WSTG-SESS-01", "wstg id"),
        ("WSTG-APPE-D", "wstg id"),
        ("WSTG-BUSL-$$", "wstg id"),
        ("WSTG-INFO-##", "wstg id"),
    ],
)
def test_a_line_that_is_only_an_id_is_dropped(line: str, kind: str) -> None:
    assert strip_line(line) == (None, [(kind, line)])


@pytest.mark.parametrize(
    ("line", "after", "ident"),
    [
        ("AC-11 DEVICE LOCK", "DEVICE LOCK", "AC-11"),
        (
            "AC-2(1) AUTOMATED SYSTEM ACCOUNT MANAGEMENT",
            "AUTOMATED SYSTEM ACCOUNT MANAGEMENT",
            "AC-2(1)",
        ),
        (
            "b. Protect media defined in MP-4a until destroyed",
            "b. Protect media defined in until destroyed",
            "MP-4a",
        ),
        (
            "Verify input validation. ([C5](https://owasp.org/www-project-proactive-controls/#div))",
            "Verify input validation.",
            "([C5](https://owasp.org/www-project-proactive-controls/#div))",
        ),
        (
            "for reuse by the organization. [Formerly PW.3.1]",
            "for reuse by the organization.",
            "[Formerly PW.3.1]",
        ),
    ],
)
def test_inline_ids_are_removed_and_the_rest_kept(line: str, after: str, ident: str) -> None:
    stripped, removed = strip_line(line)
    assert stripped == after and [i for _, i in removed] == [ident]
    assert only_ids_removed(line, after, removed)


@pytest.mark.parametrize(
    "line",
    [
        "Use TLS 1.2 or later",  # version numbers inside a sentence are content
        "the top 1,000 or 10,000 most common passwords",
        "MD5, SHA1 and SHA-1 must not be used; use UTF-8 and HTML5",
        "7.1 Overview of the process",  # a number followed by words is not a bare id
        "Level 1 (L1) and Level 3 (L3)",
        "random bit generators per NIST SP 800-90Ar1",  # a document, not a section id
        "U2F tokens and PKCS#1 v1.5 padding",
        "AC power and IA requirements",  # family letters without a control number
    ],
)
def test_content_with_digits_is_never_touched(line: str) -> None:
    assert strip_line(line) == (line, [])


def test_strip_ids_drops_id_only_lines_and_keeps_order() -> None:
    text = "Enforce high entropy session tokens\nVerify 64 bits of entropy.\n7.1\nC6\nWSTG-SESS-01"
    stripped, removed = strip_ids(text)
    assert stripped == "Enforce high entropy session tokens\nVerify 64 bits of entropy."
    assert [i for _, i in removed] == ["7.1", "C6", "WSTG-SESS-01"]
    assert only_ids_removed(text, stripped, removed)


def test_nothing_else_cut_check_catches_a_lost_word() -> None:
    text = "AC-11 DEVICE LOCK"
    assert not only_ids_removed(text, "LOCK", [("nist-800-53 control", "AC-11")])
    assert not only_ids_removed(text, "LOCK DEVICE", [("nist-800-53 control", "AC-11")])
    # repeated words (the id's "1" also appears in "1,000") do not confuse the check
    t = "top 1,000 passwords\n5.1.1.2"
    assert only_ids_removed(t, "top 1,000 passwords", [("nist-800-63 section", "5.1.1.2")])


def test_prompt_shows_no_ids_from_query_or_candidates() -> None:
    prompt = build_prompt(
        "AC-11 DEVICE LOCK\na. Prevent further access; see AC-2(1).",
        ["Session lock\nC6\nWSTG-SESS-07\n5.1.2.2", "Account management\nAC-2 ACCOUNT MANAGEMENT"],
    )
    for ident in ("AC-11", "AC-2", "C6", "WSTG", "5.1.2.2"):
        assert ident not in prompt
    assert "DEVICE LOCK\na. Prevent further access; see ." in prompt
    assert "Session lock\n>>>" in prompt and "ACCOUNT MANAGEMENT" in prompt


def test_changing_a_pattern_changes_the_template_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    before = prompt_template_sha()
    patterns = dict(prompt_ids.INLINE_IDS)
    patterns["extra"] = re.compile(r"XYZ-\d")
    monkeypatch.setattr(prompt_ids, "INLINE_IDS", patterns)
    assert prompt_template_sha() != before
    assert verifier.PROMPT_VERSION == "v3"
