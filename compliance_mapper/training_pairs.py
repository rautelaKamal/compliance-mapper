"""Step 6 training pairs (fine-tuning the embedding model) and their leakage rules.

Standard library only. The training notebook imports this module on a cloud GPU from the
cloned repo's root (`python -m scripts.train_step6`, no pip install: the platforms run
Python 3.13), so nothing here may import numpy, psycopg or torch, directly or through
another compliance_mapper module. The four modules imported below (prompt_ids,
records, restricted, topic_text) use the standard library only.

A pair is (the text of one section of a training standard -> one of its expert topics).
Training standards are the standards with expert ("Linked To") links, minus the three eval
standards and the two licence-restricted ones (EXCLUDED_STANDARDS). Whole training
standards are held out as the validation set, the way DEV holds out the query's standard.

Id-only anchors (lead, 2026-12-05): OpenCRE gives some standards only an id as section
text ("5.1.1.1", "C1", "WSTG-ATHN-01"). A pair from such a section would teach id -> topic,
not meaning, so it is no anchor (is_id_only). The section stays in the topic texts, as it
is in the eval index's topic texts.

Leakage rules (the owner: no DEV/TEST case id, no NIST/ISO/CWE section id or title in
the training data). Each rule becomes a LeakCheck, a regular expression tied to the eval
case it protects; a training section that matches any check is dropped everywhere:
  b  a DEV or TEST case id, as a plain substring;
  c  a NIST "<control id> <title>" string (any case), or the control id as a whole token;
  d  a CWE id of an eval case ("CWE-79", "CWE 79", "CWE:79", "CWE79") as a whole token;
  e  an eval case title (NIST, CWE, ISO 27001) of 4 or more words, any case.
Rule a (only training standards) holds by construction: only their sections are read.
"""

import json
import random
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from compliance_mapper.prompt_ids import strip_ids, words
from compliance_mapper.records import EXPERT_LINK, Link, Section, Topic, read_jsonl
from compliance_mapper.restricted import FULL_TEXT_STANDARDS
from compliance_mapper.topic_text import build_topic_text, sections_by_topic

NIST = "NIST 800-53 v5"
ISO = "ISO 27001"
CWE = "CWE"
EVAL_STANDARDS = frozenset({NIST, ISO, CWE})

# Never a source of training text: the eval standards, and the standards whose text must
# not leave this machine (compliance_mapper/restricted.py; ISO 27001 is both).
EXCLUDED_STANDARDS = frozenset({NIST, ISO, CWE, "Cloud Controls Matrix", "ETSI"})

AUTO_LINK = "Automatically linked to"  # counted for the record, never used

# Validation = whole training standards (owner, 2026-12-05).
VALIDATION_SEED = 20261205
VALIDATION_MIN_PERCENT = 13
VALIDATION_MAX_PERCENT = 17

# A title with this many words or more is specific enough to leak; shorter titles
# ("Account Management") are generic phrases and are only counted.
LONG_TITLE_WORDS = 4

# File names inside step6/data/ (the directory itself is chosen by the caller).
PAIRS_FILE = "pairs.jsonl"
TOPICS_FILE = "topics.jsonl"
MANIFEST_FILE = "manifest.json"


# --- Reading the step-6 data files -------------------------------------------------------


def read_pairs(path: Path) -> list[dict[str, Any]]:
    """Read step6/data/pairs.jsonl: one dict per (anchor section, expert topic) pair."""
    return read_jsonl(path)


def read_training_topics(path: Path) -> list[dict[str, Any]]:
    """Read step6/data/topics.jsonl: one dict per topic with its training sections."""
    return read_jsonl(path)


def jsonl_text(rows: Iterable[dict[str, Any]]) -> str:
    """The JSONL text of rows, in records.write_jsonl's format (sorted keys, UTF-8 as is).

    Built in memory so the builder can check and hash the exact bytes before writing.
    """
    return "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows)


# --- Which standards and sections give pairs ---------------------------------------------


def is_pair_source(section: Section) -> bool:
    """True if a section can give pairs: it has non-empty text and at least one expert link."""
    return bool(section.section_text.strip()) and bool(section.expert_cre_ids())


def training_standards(sections: Iterable[Section]) -> list[str]:
    """Sorted names of the standards that give training pairs.

    A standard is used if one of its sections can give pairs and it is not excluded. It
    must also be on restricted.FULL_TEXT_STANDARDS, because its text goes into committed
    files; a standard off that list raises ValueError instead of being used silently.
    """
    names = {s.standard_name for s in sections if is_pair_source(s)} - EXCLUDED_STANDARDS
    not_allowed = sorted(names - FULL_TEXT_STANDARDS)
    if not_allowed:
        raise ValueError(f"not on restricted.FULL_TEXT_STANDARDS: {not_allowed}")
    return sorted(names)


def automatic_link_counts(sections: Iterable[Section], standards: Iterable[str]) -> dict[str, int]:
    """Number of machine-made links per standard: counted for the record, never used."""
    counts = dict.fromkeys(sorted(standards), 0)
    for section in sections:
        if section.standard_name in counts:
            auto = sum(1 for link in section.links if link.link_type == AUTO_LINK)
            counts[section.standard_name] += auto
    return counts


# --- Eval cases: ids and titles ----------------------------------------------------------


def split_case_id(case_id: str) -> tuple[str, str]:
    """'CWE:79' -> ('CWE', '79'). Case ids are '<standard>:<section id>'."""
    standard, section_id = case_id.split(":", 1)
    return standard, section_id


def nist_control_id(section_id: str) -> str:
    """NIST control id of a section id: 'AC-2 ACCOUNT MANAGEMENT' -> 'AC-2'."""
    return section_id.split(" ", 1)[0]


def nist_title(section_id: str) -> str:
    """NIST title of a section id: 'AC-2 ACCOUNT MANAGEMENT' -> 'ACCOUNT MANAGEMENT'.

    Some ids have no title ('SC-23(1)'); they give ''.
    """
    parts = section_id.split(" ", 1)
    return parts[1].strip() if len(parts) == 2 else ""


def case_section_texts(case_ids: Iterable[str], sections: Iterable[Section]) -> dict[str, str]:
    """Section text of every eval case that is not NIST (CWE and ISO 27001 titles).

    NIST titles are part of their case ids, so they need no lookup. Raises ValueError if a
    case has no section in the data, because its title could then not be checked.
    """
    by_case_id = {f"{s.standard_name}:{s.section_id}": s.section_text for s in sections}
    wanted = [c for c in case_ids if split_case_id(c)[0] != NIST]
    missing = sorted(c for c in wanted if c not in by_case_id)
    if missing:
        raise ValueError(f"{len(missing)} eval cases have no section in the data")
    return {c: by_case_id[c] for c in wanted}


def eval_titles(case_ids: Iterable[str], section_texts: dict[str, str]) -> dict[str, str]:
    """Title of every eval case whose title is known, keyed by case id.

    NIST titles come from the case id; CWE and ISO 27001 titles are their section texts
    (section_texts: case id -> text). Cases with no title, or not in section_texts, are
    left out: callers that need every title check that first (case_section_texts).
    """
    titles: dict[str, str] = {}
    for case_id in case_ids:
        standard, section_id = split_case_id(case_id)
        if standard == NIST:
            title = nist_title(section_id)
        else:
            title = section_texts.get(case_id, "").strip()
        if title:
            titles[case_id] = title
    return titles


def is_long_title(title: str) -> bool:
    """True if a title has LONG_TITLE_WORDS (4) words or more, so it is filtered."""
    return len(title.split()) >= LONG_TITLE_WORDS


# --- Leakage checks ----------------------------------------------------------------------


@dataclass(frozen=True)
class LeakCheck:
    """One thing that must not appear in training text.

    rule is the rule letter (b, c, d or e, module docstring), case_id the eval case it
    protects, and pattern the regular expression that finds it.
    """

    rule: str
    case_id: str
    pattern: re.Pattern[str]


def token_pattern(token: str) -> re.Pattern[str]:
    """Find token as a whole token, in any case: no letter or digit right before or after.

    'AC-2' matches 'see AC-2.' and 'AC-2(1)' (an enhancement of AC-2) but not 'AC-20'.
    """
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])", re.IGNORECASE)


def case_id_check(case_id: str) -> LeakCheck:
    """Rule b: the case id itself, as a plain (case-sensitive) substring."""
    return LeakCheck("b", case_id, re.compile(re.escape(case_id)))


def nist_checks(case_id: str) -> list[LeakCheck]:
    """Rule c: the NIST '<control id> <title>' string (any case) and the control id token."""
    _, section_id = split_case_id(case_id)
    return [
        LeakCheck("c", case_id, re.compile(re.escape(section_id), re.IGNORECASE)),
        LeakCheck("c", case_id, token_pattern(nist_control_id(section_id))),
    ]


def cwe_check(case_id: str) -> LeakCheck:
    """Rule d: the CWE id as a whole token, written CWE-79, CWE 79, CWE:79 or CWE79.

    CWE case ids are 'CWE:<number>'; anything else raises ValueError, so a change in
    the id format cannot switch the check off unnoticed.
    """
    _, number = split_case_id(case_id)
    if not number.isdigit():
        raise ValueError(f"CWE case id without a plain number: {case_id!r}")
    pattern = rf"(?<![A-Za-z0-9])CWE[-: ]?{number}(?![0-9])"
    return LeakCheck("d", case_id, re.compile(pattern, re.IGNORECASE))


def title_check(case_id: str, title: str) -> LeakCheck:
    """Rule e: an eval case title, as a substring in any case."""
    return LeakCheck("e", case_id, re.compile(re.escape(title), re.IGNORECASE))


def leak_checks(case_ids: Iterable[str], titles: dict[str, str]) -> list[LeakCheck]:
    """Every check for these eval cases: b for each, c for NIST, d for CWE, e for long titles.

    titles (case id -> title, from eval_titles) may cover only some cases; short titles
    give no check (they are counted instead, title_occurrences).
    """
    checks: list[LeakCheck] = []
    for case_id in sorted(set(case_ids)):
        standard, _ = split_case_id(case_id)
        checks.append(case_id_check(case_id))
        if standard == NIST:
            checks += nist_checks(case_id)
        if standard == CWE:
            checks.append(cwe_check(case_id))
    for case_id, title in sorted(titles.items()):
        if is_long_title(title):
            checks.append(title_check(case_id, title))
    return checks


def find_leaks(texts: Iterable[str], checks: Iterable[LeakCheck]) -> list[tuple[str, str]]:
    """Sorted unique (rule, case id) of every check that matches any of the texts."""
    strings = list(texts)  # read twice below, so an iterator would be used up
    found = {(c.rule, c.case_id) for c in checks for t in strings if c.pattern.search(t)}
    return sorted(found)


def case_ids_in(text: str, case_ids: Iterable[str]) -> list[str]:
    """Rule b on a whole file: every case id that occurs in text as a plain substring."""
    return sorted(c for c in set(case_ids) if c in text)


@dataclass(frozen=True)
class Drop:
    """A training section left out of the data, with every (rule, eval case id) it broke."""

    standard: str
    section_id: str
    reasons: list[tuple[str, str]]


def filter_sections(
    sections: Iterable[Section], checks: list[LeakCheck]
) -> tuple[list[Section], list[Drop]]:
    """Split sections into kept ones and dropped ones (a check matched its id or text).

    A dropped section is gone everywhere: it is neither an anchor nor part of a topic text.
    """
    kept: list[Section] = []
    drops: list[Drop] = []
    for section in sections:
        reasons = find_leaks([section.section_id, section.section_text], checks)
        if reasons:
            drops.append(Drop(section.standard_name, section.section_id, reasons))
        else:
            kept.append(section)
    return kept, drops


def is_id_only(text: str) -> bool:
    """True if no word is left once prompt_ids.strip_ids has removed the ids from text.

    strip_ids drops a line that is only a NIST 800-63 section ("5.1.1.1"), a Proactive
    Control ("C6") or a WSTG id ("WSTG-ATHN-01"), and removes NIST 800-53 control ids,
    SSDF "[Formerly ...]" notes and Proactive Control links inside a line. A descriptive
    name such as "Authentication Cheat Sheet" keeps its words.
    """
    stripped, _ = strip_ids(text)
    return not words(stripped)


def split_id_only(sections: Iterable[Section]) -> tuple[list[Section], list[Section]]:
    """Split kept sections into anchors and id-only sections (topic texts only, no pairs)."""
    anchors: list[Section] = []
    id_only: list[Section] = []
    for section in sections:
        if is_id_only(section.section_text):
            id_only.append(section)
        else:
            anchors.append(section)
    return anchors, id_only


def title_occurrences(titles: dict[str, str], texts: Iterable[str]) -> dict[str, int]:
    """For each title (case id -> title), how many texts contain it, in any case."""
    lowered = [t.lower() for t in texts]
    return {c: sum(1 for t in lowered if title.lower() in t) for c, title in titles.items()}


# --- Validation standards ----------------------------------------------------------------


def pair_counts(sections: Iterable[Section]) -> dict[str, int]:
    """Number of pairs per standard: one per expert topic of each section."""
    counts: Counter[str] = Counter()
    for section in sections:
        counts[section.standard_name] += len(section.expert_cre_ids())
    return dict(sorted(counts.items()))


def validation_walk_order(standards: Iterable[str], seed: int = VALIDATION_SEED) -> list[str]:
    """The standards sorted by name, then shuffled with random.Random(seed)."""
    order = sorted(standards)
    random.Random(seed).shuffle(order)
    return order


def select_validation_standards(
    counts: dict[str, int],
    seed: int = VALIDATION_SEED,
    min_percent: int = VALIDATION_MIN_PERCENT,
    max_percent: int = VALIDATION_MAX_PERCENT,
) -> list[str]:
    """Pick whole standards as the validation set (owner rule, 2026-12-05).

    counts holds every training standard, with 0 for one that gives no pair. Walk
    validation_walk_order (all of them); skip a standard with no pairs (nothing to
    validate on, and holding it out would only take its text out of the training topic
    texts); add a standard only if the running pair total stays at most max_percent of
    all pairs; stop as soon as the total is at least min_percent. Percentages are compared
    in whole numbers (100 * part vs percent * total), so no rounding is involved. Returns
    the chosen names sorted; raises ValueError if the walk ends below min_percent.
    """
    total = sum(counts.values())
    if total == 0:
        raise ValueError("no pairs to split")
    chosen: list[str] = []
    running = 0
    for name in validation_walk_order(counts, seed):
        if counts[name] > 0 and 100 * (running + counts[name]) <= max_percent * total:
            chosen.append(name)
            running += counts[name]
        if 100 * running >= min_percent * total:
            return sorted(chosen)
    raise ValueError(f"no walk reaches {min_percent}% of {total} pairs; got {running}")


# --- The two data files ------------------------------------------------------------------


def pair_rows(sections: Iterable[Section], validation: Iterable[str]) -> list[dict[str, Any]]:
    """One row per (section, expert topic), sorted by (split, standard, section_id, cre_id).

    split is "val" for a validation standard's section and "train" otherwise. gold_cre_ids
    lists all the section's expert topics, so a trainer can skip them as negatives.
    """
    held_out = set(validation)
    rows: list[dict[str, Any]] = []
    for section in sections:
        gold = section.expert_cre_ids()
        for cre_id in gold:
            rows.append(
                {
                    "split": "val" if section.standard_name in held_out else "train",
                    "standard": section.standard_name,
                    "section_id": section.section_id,
                    "anchor": section.section_text,
                    "cre_id": cre_id,
                    "gold_cre_ids": gold,
                }
            )
    return sorted(rows, key=lambda r: (r["split"], r["standard"], r["section_id"], r["cre_id"]))


def topic_rows(topics: Iterable[Topic], sections: Iterable[Section]) -> list[dict[str, Any]]:
    """One row per topic, sorted by cre_id, with its expert-linked (kept) training sections.

    sections must already be the kept training sections; each topic lists them sorted by
    (standard, section_id), the order build_topic_text uses.
    """
    grouped = sections_by_topic(sections)
    rows: list[dict[str, Any]] = []
    for topic in sorted(topics, key=lambda t: t.cre_id):
        linked = sorted(
            grouped.get(topic.cre_id, []), key=lambda s: (s.standard_name, s.section_id)
        )
        rows.append(
            {
                "cre_id": topic.cre_id,
                "name": topic.name,
                "parent_cre_ids": sorted(topic.parent_cre_ids),
                "sections": [
                    {
                        "standard": s.standard_name,
                        "section_id": s.section_id,
                        "text": s.section_text,
                    }
                    for s in linked
                ],
            }
        )
    return rows


# --- Topic texts for training (used by the notebook) -------------------------------------


def training_topic_text(topic: dict[str, Any], exclude: frozenset[str]) -> str:
    """The text of one topic (a topics.jsonl row) without the sections of excluded standards.

    The same format as the eval index: it calls topic_text.build_topic_text (name, then
    the sections' texts sorted by (standard, section_id), deduplicated, cut to its
    DEFAULT_MAX_CHARS). build_topic_text holds out one standard only, so the excluded
    standards are removed here first and it is called with exclude_standard="" (no
    standard has that name), as topic_text.build_live_topic_text does.
    """
    cre_id = topic["cre_id"]
    linked = [
        Section(
            standard_name=s["standard"],
            section_id=s["section_id"],
            section_text=s["text"],
            hyperlink=None,
            opencre_doc_id="",
            links=[Link(cre_id=cre_id, link_type=EXPERT_LINK)],
        )
        for s in topic["sections"]
        if s["standard"] not in exclude
    ]
    return build_topic_text(Topic(cre_id=cre_id, name=topic["name"]), linked, exclude_standard="")


def corpus_for(
    topics: list[dict[str, Any]], anchor_standard: str | None, validation_standards: frozenset[str]
) -> dict[str, str]:
    """{cre_id: topic text} that an anchor from anchor_standard is matched against.

    The validation standards are always left out, and so is the anchor's own standard
    (mirrors the exclude:<X> index at eval time, and stops the model from matching copied
    text). anchor_standard None gives the validation corpus: a validation anchor's own
    standard is then left out already.
    """
    exclude = set(validation_standards)
    if anchor_standard is not None:
        exclude.add(anchor_standard)
    return {t["cre_id"]: training_topic_text(t, frozenset(exclude)) for t in topics}
