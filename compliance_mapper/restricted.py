"""Standards whose section text must never be written to a file this public repo tracks.

Owner decision (2026-12-03): the section texts (titles) of these standards are not
committed: ISO says "Any unauthorized use such as copying, scanning or distribution is
prohibited" (https://www.iso.org/copyright.html, docs/EVAL-GATE.md), and the Cloud
Controls Matrix and ETSI texts were not cleared for redistribution either. Their text
stays usable locally (data/processed, the database, scored runs); only generated files
that get committed (docs, the eval-gate fixture, test fixtures) must leave it out.

Their section ids and the OpenCRE topic names they link to are not their text and may
appear. A few OpenCRE section ids carry a title inside the id (for example ISO 27001 has
two "5.10 <title>" ids), so code that prints an id of these standards uses public_id().

A second rule covers what the running service shows (owner, 2026-12-03): GET
/topics/{cre_id}, which the UI and the MCP clients display, returns a standard's full
section text only if the standard is on a small allow-list (shown_text()). Any other
standard's section is shown by its id and title only (its id alone when OpenCRE gives
it no title), never its full text; shown_id() keeps a hidden text out of the id too.
"""

RESTRICTED_STANDARDS = frozenset({"ISO 27001", "Cloud Controls Matrix", "ETSI"})

# What a generated file shows in place of restricted text.
OMITTED = "[text omitted: licence]"


def is_restricted(standard_name: str) -> bool:
    """True if this standard's section text must not appear in a committed file."""
    return standard_name in RESTRICTED_STANDARDS


def public_text(standard_name: str, text: str) -> str:
    """The text itself, or the OMITTED marker when the standard is restricted."""
    return OMITTED if is_restricted(standard_name) else text


def public_id(standard_name: str, section_id: str) -> str:
    """A section id safe to print: a restricted standard's id loses anything after a space.

    OpenCRE ids of the form "5.10 <title>" repeat the title; the part before the first
    space ("5.10") is the plain id. Other standards' ids are kept.
    """
    if not is_restricted(standard_name) or " " not in section_id:
        return section_id
    return section_id.split(" ", 1)[0] + " " + OMITTED


# The allow-list: standards whose full section text the service may show (owner decision
# 2026-12-03). Their licences were checked and none forbids reuse; the open questions
# are listed in NOTICE.md.
FULL_TEXT_STANDARDS = frozenset(
    {
        "ASVS",
        "BIML",
        "CWE",
        "DevSecOps Maturity Model (DSOMM)",
        "ENISA",
        "MITRE ATLAS",
        "NIST 800-53 v5",
        "NIST 800-63",
        "NIST AI 100-2",
        "NIST SSDF",
        "OWASP AI Exchange",
        "OWASP Cheat Sheets",
        "OWASP Proactive Controls",
        "OWASP Top 10 2021",
        "OWASP Top10 for LLM",
        "OWASP Top10 for ML",
        "OWASP Web Security Testing Guide (WSTG)",
        "SAMM",
    }
)

# Standards off the allow-list whose OpenCRE section text is only the section's title,
# so the title is shown. PCI DSS is not here: OpenCRE gives it no title, only the full
# requirement text, so only its id is shown. The same holds for any standard not named
# in either list (CAPEC, Secure Headers, or one added later).
TITLE_TEXT_STANDARDS = frozenset({"ISO 27001", "Cloud Controls Matrix", "ETSI"})

# A title is short. A longer text of a TITLE_TEXT_STANDARDS standard is treated as full
# text and not shown, so a future change in OpenCRE's data cannot put full text on screen.
MAX_TITLE_CHARS = 120


def shown_text(standard_name: str, text: str) -> str:
    """The section text the service may show: the text itself, or the OMITTED marker.

    Full text for allow-listed standards; the title for TITLE_TEXT_STANDARDS (their text
    is the title, if it is short enough to be one); OMITTED for every other standard, so
    the section appears as its id alone.
    """
    if standard_name in FULL_TEXT_STANDARDS:
        return text
    if standard_name in TITLE_TEXT_STANDARDS and len(text) <= MAX_TITLE_CHARS:
        return text
    return OMITTED


def shown_id(standard_name: str, section_id: str, text: str) -> str:
    """The section id the service may show: without the text when that text is hidden.

    Ingest renames colliding ids to "<section_id> <section_text>" (docs/CONTRACTS.md), so
    an id can repeat the text. When shown_text hides the text, that repeated text is cut
    from the end of the id; otherwise the id is kept as it is.
    """
    suffix = " " + text
    if shown_text(standard_name, text) == OMITTED and section_id.endswith(suffix):
        return section_id[: -len(suffix)]
    return section_id
