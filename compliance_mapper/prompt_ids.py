"""Strip standards' section and control ids from the LLM verifier's prompt (prompt only).

Why: an id such as "AC-11", "WSTG-SESS-01" or "C6" carries no meaning for judging a
match, but it is a hook the model could use to recall OpenCRE's published mappings
from training. The owner decided (2026-11-30) to remove them from the PROMPT only: the
search index, the retriever and every earlier step are unchanged ("topic text v2", which
would change the index, stays parked). Titles and statements are kept word for word.

One pattern list, built from the ids that actually occur in the DEV prompts:
- WHOLE-LINE ids: a line that is nothing but an id is dropped (bare numbers are only
  ever removed this way, so "TLS 1.2" or "1,000" inside a sentence are never touched);
- INLINE ids: removed wherever they appear, and the spaces around them tidied.
"""

import re
from collections import Counter
from collections.abc import Sequence

# NIST SP 800-53 rev 5 control families (the only two-letter prefixes treated as ids).
NIST_FAMILIES = "AC|AT|AU|CA|CM|CP|IA|IR|MA|MP|PE|PL|PM|PS|PT|RA|SA|SC|SI|SR"  # 20 families

# A line that fully matches one of these is only an id and is dropped.
WHOLE_LINE_IDS: dict[str, re.Pattern[str]] = {
    # NIST SP 800-63 sections, e.g. "5.1.2.2", "7.1"; appendix sections, e.g. "A.3"
    "nist-800-63 section": re.compile(r"(?:\d+(?:\.\d+)+|[A-Z]\.\d+)"),
    # OWASP Proactive Controls, "C1".."C10"
    "proactive control": re.compile(r"C\d{1,2}"),
    # OWASP Web Security Testing Guide, e.g. "WSTG-SESS-01", "WSTG-APPE-D", and the
    # placeholder forms "WSTG-BUSL-$$" / "WSTG-INFO-##" that occur in the data
    "wstg id": re.compile(r"WSTG-[A-Z]{4}-(?:\d{2}|[A-Z]|\$\$|##)"),
}

# Removed wherever they appear (order matters: the link contains "C7").
INLINE_IDS: dict[str, re.Pattern[str]] = {
    # ASVS reference to a Proactive Control: "([C7](https://owasp.org/...))"
    "proactive control link": re.compile(r"\(\[C\d{1,2}\]\([^()\s]*\)\)"),
    # NIST SSDF cross-reference: "[Formerly PW.3.1]"
    "ssdf former id": re.compile(r"\[Formerly [A-Z]{2}\.\d+(?:\.\d+)*\]"),
    # NIST SP 800-53 control id, optional enhancement and item: "AC-11", "AC-2(1)", "MP-4a"
    "nist-800-53 control": re.compile(
        rf"\b(?:{NIST_FAMILIES})-\d{{1,2}}(?:\(\d{{1,2}}\))?[a-z]?(?![\w(-])"
    ),
}


def strip_line(line: str) -> tuple[str | None, list[tuple[str, str]]]:
    """One line without its ids, and the (kind, id) pairs removed.

    Returns None for a line that was only an id (or nothing but ids), so it is dropped.
    """
    bare = line.strip()
    for kind, pattern in WHOLE_LINE_IDS.items():
        if pattern.fullmatch(bare):
            return None, [(kind, bare)]
    removed: list[tuple[str, str]] = []
    for kind, pattern in INLINE_IDS.items():
        removed += [(kind, m.group(0)) for m in pattern.finditer(line)]
        line = pattern.sub(" ", line)
    if not removed:
        return line, []
    tidy = re.sub(r"[ \t]{2,}", " ", line).strip()  # only the gap the id left is closed
    return (tidy or None), removed


def strip_ids(text: str) -> tuple[str, list[tuple[str, str]]]:
    """A text without section/control ids, and every (kind, id) removed, in order.

    Lines that held only an id are dropped; all other text is kept word for word.
    """
    kept: list[str] = []
    removed: list[tuple[str, str]] = []
    for line in text.split("\n"):
        new, gone = strip_line(line)
        removed += gone
        if new is not None:
            kept.append(new)
    return "\n".join(kept), removed


def words(text: str) -> list[str]:
    """The text's words with punctuation stuck to an id split off, for comparing texts."""
    return re.findall(r"[^\s.,;:()\[\]]+", text)


def is_subsequence(short: Sequence[str], long: Sequence[str]) -> bool:
    """True if every item of `short` appears in `long`, in the same order."""
    it = iter(long)
    return all(any(item == other for other in it) for item in short)


def only_ids_removed(original: str, stripped: str, removed: Sequence[tuple[str, str]]) -> bool:
    """True if the stripped text is the original minus the removed ids, and nothing else.

    The check behind "nothing else is cut", in two parts:
    1. the stripped text's words all appear in the original, in the same order;
    2. the words that are missing are exactly the words of the removed ids.
    """
    before, after = words(original), words(stripped)
    missing = Counter(before) - Counter(after)
    id_words = Counter(w for _, ident in removed for w in words(ident))
    return is_subsequence(after, before) and missing == id_words


def patterns_fingerprint() -> list[str]:
    """Every pattern as text, for the prompt-template hash (any edit forces new calls)."""
    groups = (WHOLE_LINE_IDS, INLINE_IDS)
    return [f"{kind}={pattern.pattern}" for group in groups for kind, pattern in group.items()]
