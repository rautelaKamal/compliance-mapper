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
