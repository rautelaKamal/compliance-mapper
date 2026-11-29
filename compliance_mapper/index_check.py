"""Check that no text of the held-out standard is inside the search index.

Used for NIST: when NIST 800-53 v5 is held out, neither its OpenCRE titles nor its
official OSCAL statements may appear in any topic text of the 'exclude:NIST 800-53 v5'
variant. The check is a plain case-insensitive substring search, so it is easy to trust.
"""

from collections.abc import Iterable

# Statement lines shorter than this are skipped: generic fragments such as
# "Manage system authenticators by:" could appear in any text by coincidence.
MIN_STATEMENT_LINE_WORDS = 6


def statement_lines(
    statements: Iterable[str], min_words: int = MIN_STATEMENT_LINE_WORDS
) -> list[str]:
    """Split statements into their item lines and keep the ones with at least min_words words."""
    lines = {line.strip() for text in statements for line in text.split("\n")}
    return sorted(line for line in lines if len(line.split()) >= min_words)


def find_held_out_text(
    topic_texts: dict[str, str], held_out_texts: Iterable[str]
) -> list[tuple[str, str]]:
    """Return every (cre_id, held-out text) pair where the held-out text is inside a topic text.

    Case-insensitive, whitespace-trimmed. An empty list means the index is clean.
    """
    needles = sorted({t.strip().lower() for t in held_out_texts if t.strip()})
    found: list[tuple[str, str]] = []
    for cre_id in sorted(topic_texts):
        haystack = topic_texts[cre_id].lower()
        found.extend((cre_id, needle) for needle in needles if needle in haystack)
    return found
