"""Diagnostic case groups (docs/EVAL-RULES.md: diagnostics only, never the headline)."""

import re

# NIST "<family>-1 Policy and Procedures" controls. Their OpenCRE titles differ only in the
# two-letter family code, so a title-only query cannot tell them apart. Case-insensitive:
# some OpenCRE titles are all capitals ("AC-1 POLICY AND PROCEDURES").
POLICY_TITLE = re.compile(r"^[A-Z]{2}-1 Policy and Procedures$", re.IGNORECASE)


def is_policy_case(section_id: str) -> bool:
    """True for a NIST 'XX-1 Policy and Procedures' case, judged by its OpenCRE title."""
    return POLICY_TITLE.match(section_id.strip()) is not None
