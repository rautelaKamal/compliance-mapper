"""Build the step-6 training data (step6/data/) and its report (docs/STEP6-DATA.md).

    uv run python -m scripts.build_training_pairs

Light: no model, no database, no network. Reads data/processed/topics.jsonl and
sections.jsonl, and the case ids (DEV and TEST) of the committed NIST and ISO 27001 + CWE
split files, for the leakage filters only: nothing is scored. Writes:

    step6/data/pairs.jsonl     one line per (training section, expert topic) pair
    step6/data/topics.jsonl    one line per topic, with its training sections
    step6/data/manifest.json   standards, validation choice, counts, drops, hashes
    docs/STEP6-DATA.md         the report (every number in it comes from this script)

The rules (which standards, which pairs, id-only anchors, the validation choice, the
leakage filters) are in compliance_mapper/training_pairs.py. The data files hold no eval
case id: the build fails if one would be written.
"""

import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from compliance_mapper.config import DOCS_DIR, REPO_ROOT, SECTIONS_JSONL, TOPICS_JSONL
from compliance_mapper.records import Section, Topic, read_sections, read_topics
from compliance_mapper.restricted import public_id
from compliance_mapper.splits import read_split_file, select_case_ids
from compliance_mapper.training_pairs import (
    EVAL_STANDARDS,
    EXCLUDED_STANDARDS,
    MANIFEST_FILE,
    PAIRS_FILE,
    TOPICS_FILE,
    VALIDATION_MAX_PERCENT,
    VALIDATION_MIN_PERCENT,
    VALIDATION_SEED,
    Drop,
    LeakCheck,
    automatic_link_counts,
    case_ids_in,
    case_section_texts,
    eval_titles,
    filter_sections,
    is_long_title,
    is_pair_source,
    jsonl_text,
    leak_checks,
    pair_counts,
    pair_rows,
    select_validation_standards,
    split_case_id,
    split_id_only,
    title_occurrences,
    topic_rows,
    training_standards,
    validation_walk_order,
)

COMMAND = "uv run python -m scripts.build_training_pairs"
STEP6_DATA_DIR = REPO_ROOT / "step6" / "data"
REPORT_MD = DOCS_DIR / "STEP6-DATA.md"
SPLIT_FILES = (
    REPO_ROOT / "splits" / "nist-800-53-v5.json",
    REPO_ROOT / "splits" / "pool-iso-27001-cwe.json",
)

RULES = {
    "b": "a DEV or TEST case id, as a plain substring",
    "c": "a NIST '<control id> <title>' string (any case), or the control id as a whole token",
    "d": "a CWE id of an eval case (CWE-<n>, CWE <n>, CWE:<n>, CWE<n>) as a whole token",
    "e": "an eval case title of 4 or more words (NIST, CWE, ISO 27001), any case",
}
ID_ONLY_RULE = (
    "id-only anchor: no word is left once compliance_mapper.prompt_ids.strip_ids has "
    "removed the ids from the section text; the section gives no pair but stays in the "
    "topic texts"
)
VALIDATION_RULE = (
    "sort the training standards by name, shuffle with random.Random(seed), walk that "
    "order skipping a standard with no pairs and adding a standard only if the running "
    "pair total stays at most max_percent of all pairs, and stop once it is at least "
    "min_percent"
)


def all_case_ids(split_paths: tuple[Path, ...]) -> list[str]:
    """DEV and TEST case ids of the eval split files (ids only, for the leakage filters)."""
    ids: set[str] = set()
    for path in split_paths:
        ids |= select_case_ids(read_split_file(path), "all")
    return sorted(ids)


def public_case_id(case_id: str) -> str:
    """A case id safe to print: a restricted standard's title inside the id is omitted."""
    standard, section_id = split_case_id(case_id)
    return f"{standard}:{public_id(standard, section_id)}"


def file_entry(text: str) -> dict[str, Any]:
    """SHA-256, size in bytes and line count of a file's exact text."""
    data = text.encode("utf-8")
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "lines": len(text.splitlines()),
    }


def per_standard_counts(
    kept: list[Section],
    anchors: list[Section],
    id_only: list[Section],
    drops: list[Drop],
    auto: dict[str, int],
    validation: list[str],
) -> dict[str, dict[str, Any]]:
    """Per standard: its split, anchors and pairs, id-only anchors, topic sections, drops.

    kept are the sections that passed the leakage filters (all are in the topic texts);
    split_id_only divides them into anchors (they give pairs) and id-only anchors.
    """
    anchor_sections = Counter(s.standard_name for s in anchors)
    id_only_sections = Counter(s.standard_name for s in id_only)
    topic_sections = Counter(s.standard_name for s in kept)
    pairs = pair_counts(anchors)
    id_only_pairs = pair_counts(id_only)
    dropped = Counter(d.standard for d in drops)
    return {
        name: {
            "split": "val" if name in validation else "train",
            "anchor_sections": anchor_sections[name],
            "pairs": pairs.get(name, 0),
            "id_only_anchor_sections": id_only_sections[name],
            "id_only_pairs_not_made": id_only_pairs.get(name, 0),
            "topic_sections": topic_sections[name],
            "dropped_sections": dropped[name],
            "automatic_links_not_used": auto[name],
        }
        for name in sorted(auto)
    }


def split_totals(per_standard: dict[str, dict[str, Any]], split: str | None) -> dict[str, int]:
    """Standards, anchor sections and pairs of one split ("train", "val"), or of both (None)."""
    rows = [r for r in per_standard.values() if split is None or r["split"] == split]
    return {
        "standards": len(rows),
        "anchor_sections": sum(r["anchor_sections"] for r in rows),
        "pairs": sum(r["pairs"] for r in rows),
    }


def drop_rows(drops: list[Drop]) -> list[dict[str, Any]]:
    """Drops for the manifest: the section, its rules and eval standards, no case id.

    The manifest is a data file, and data files hold no eval case id (rule b); the case
    ids are printed in the report instead.
    """
    return [
        {
            "standard": d.standard,
            "section_id": d.section_id,
            "rules": sorted({rule for rule, _ in d.reasons}),
            "eval_standards": sorted({split_case_id(c)[0] for _, c in d.reasons}),
        }
        for d in drops
    ]


def id_only_rows(id_only: list[Section]) -> list[dict[str, str]]:
    """The id-only anchors for the manifest: (standard, section_id) of each, in data order."""
    return [{"standard": s.standard_name, "section_id": s.section_id} for s in id_only]


def drops_by_rule(drops: list[Drop]) -> dict[str, int]:
    """Number of dropped sections per rule (a section that broke two rules counts twice)."""
    counts = dict.fromkeys(sorted(RULES), 0)
    for d in drops:
        for rule in sorted({rule for rule, _ in d.reasons}):
            counts[rule] += 1
    return counts


def checks_by_rule(checks: list[LeakCheck]) -> dict[str, int]:
    """Number of leakage checks (regular expressions) per rule."""
    counts = dict.fromkeys(sorted(RULES), 0)
    for check in checks:
        counts[check.rule] += 1
    return counts


def titles_by_standard(titles: dict[str, str], long: bool) -> dict[str, dict[str, str]]:
    """Long (4+ words) or short eval titles, grouped by eval standard."""
    grouped: dict[str, dict[str, str]] = {name: {} for name in sorted(EVAL_STANDARDS)}
    for case_id, title in titles.items():
        if is_long_title(title) == long:
            grouped[split_case_id(case_id)[0]][case_id] = title
    return grouped


def short_title_summary(titles: dict[str, str], texts: list[str]) -> dict[str, dict[str, int]]:
    """Per eval standard: short titles, how many occur in a training text, total occurrences.

    Counts only: short titles are generic phrases ("Account Management"), not filtered.
    """
    summary: dict[str, dict[str, int]] = {}
    for standard, short in titles_by_standard(titles, long=False).items():
        hits = title_occurrences(short, texts)
        summary[standard] = {
            "titles": len(short),
            "found": sum(1 for n in hits.values() if n),
            "occurrences": sum(hits.values()),
        }
    return summary


def build_manifest(
    *,
    today: str,
    standards: list[str],
    other_standards: list[str],
    validation: list[str],
    per_standard: dict[str, dict[str, Any]],
    topics: list[dict[str, Any]],
    drops: list[Drop],
    id_only: list[dict[str, str]],
    checks: list[LeakCheck],
    case_ids: list[str],
    titles: dict[str, str],
    kept_texts: list[str],
    files: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Everything needed to understand and re-check the data files (no eval case id)."""
    totals = {
        "train": split_totals(per_standard, "train"),
        "val": split_totals(per_standard, "val"),
        "all": split_totals(per_standard, None),
        "id_only_anchor_sections": sum(r["id_only_anchor_sections"] for r in per_standard.values()),
        "id_only_pairs_not_made": sum(r["id_only_pairs_not_made"] for r in per_standard.values()),
        "topic_sections": sum(r["topic_sections"] for r in per_standard.values()),
        "dropped_sections": len(drops),
        "topics": len(topics),
        "topics_with_training_sections": sum(1 for t in topics if t["sections"]),
    }
    long_titles = titles_by_standard(titles, long=True)
    return {
        "command": COMMAND,
        "date": today,
        "excluded_standards": sorted(EXCLUDED_STANDARDS),
        "training_standards": standards,
        "standards_without_pairs": other_standards,
        "validation": {
            "seed": VALIDATION_SEED,
            "rule": VALIDATION_RULE,
            "min_percent": VALIDATION_MIN_PERCENT,
            "max_percent": VALIDATION_MAX_PERCENT,
            "walk_order": validation_walk_order(standards),
            "standards": validation,
        },
        "per_standard": per_standard,
        "totals": totals,
        "automatic_links_not_used": {
            n: r["automatic_links_not_used"] for n, r in per_standard.items()
        },
        "drops": {"rules": RULES, "by_rule": drops_by_rule(drops), "sections": drop_rows(drops)},
        "anchor_drops": {"rule": ID_ONLY_RULE, "sections": id_only},
        "leakage_checks": {
            "eval_case_ids": len(case_ids),
            "checks_by_rule": checks_by_rule(checks),
            "long_titles_checked": {n: len(t) for n, t in long_titles.items()},
            "short_titles_counted": short_title_summary(titles, kept_texts),
        },
        "files": files,
    }


def table(header: list[str], rows: list[list[Any]]) -> list[str]:
    """Render a Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def standards_section(manifest: dict[str, Any]) -> list[str]:
    """The per-standard table (pairs per split) with train, val and total rows."""
    per = manifest["per_standard"]
    rows: list[list[Any]] = [
        [
            n,
            r["split"],
            r["anchor_sections"],
            r["pairs"],
            f"{r['id_only_anchor_sections']} ({r['id_only_pairs_not_made']})",
            r["topic_sections"],
            r["dropped_sections"],
            r["automatic_links_not_used"],
        ]
        for n, r in per.items()
    ]
    for label in ("train", "val", "all"):
        t = manifest["totals"][label]
        name = f"**{label}** ({t['standards']} standards)"
        rows.append([name, "", t["anchor_sections"], t["pairs"], "", "", "", ""])
    totals = manifest["totals"]
    header = [
        "standard",
        "split",
        "anchor sections",
        "pairs",
        "id-only anchors dropped: sections (pairs)",
        "sections in topic texts",
        "leakage drops",
        "automatic links (not used)",
    ]
    return [
        "## Training standards and pairs",
        "",
        "Excluded (eval standards, or text that must not leave this machine): "
        + ", ".join(manifest["excluded_standards"])
        + ".",
        "",
        "Not used (no section with text and an expert link): "
        + ", ".join(manifest["standards_without_pairs"])
        + ".",
        "",
        *table(header, rows),
        "",
        "**Id-only anchors** (rule `id-only anchor`, declared by the lead on 2026-12-05): "
        f"{totals['id_only_anchor_sections']} sections ({totals['id_only_pairs_not_made']} "
        "pairs) are not used as anchors, because no word is left once "
        "`compliance_mapper.prompt_ids.strip_ids` has removed their ids (OpenCRE gives them "
        "only an id as text). A pair from one would teach id → topic, not meaning. They stay "
        "in the topic texts, as they are in the eval index's topic texts. Every one is listed "
        f"in `step6/data/{MANIFEST_FILE}` (`anchor_drops`).",
        "",
        f"Leakage drops in total: {totals['dropped_sections']} sections (gone everywhere, "
        f"next section). Topics: {totals['topics']}, of which "
        f"{totals['topics_with_training_sections']} have at least one training section in "
        f"their text ({totals['topic_sections']} sections in all; the other topics are their "
        "name only).",
        "",
    ]


def validation_section(manifest: dict[str, Any]) -> list[str]:
    """The validation standards, the rule and seed that chose them, and their share."""
    v = manifest["validation"]
    val, total = manifest["totals"]["val"]["pairs"], manifest["totals"]["all"]["pairs"]
    return [
        "## Validation standards",
        "",
        f"Rule (seed `{v['seed']}`): {v['rule']} (min {v['min_percent']}%, max "
        f"{v['max_percent']}%).",
        "",
        "Walk order: " + ", ".join(v["walk_order"]) + ".",
        "",
        "Chosen: **" + "**, **".join(v["standards"]) + f"**: {val} of {total} pairs "
        f"({100 * val / total:.1f}%).",
        "",
    ]


def drops_section(manifest: dict[str, Any], drops: list[Drop]) -> list[str]:
    """Every dropped section with each rule it broke and the eval case it would leak."""
    rules = manifest["drops"]["rules"]
    checks = manifest["leakage_checks"]
    rows = [
        [d.standard, d.section_id, rule, public_case_id(case_id)]
        for d in drops
        for rule, case_id in d.reasons
    ]
    long_titles = ", ".join(f"{n} {k}" for k, n in checks["long_titles_checked"].items())
    return [
        "## Leakage filters and drops",
        "",
        f"Checked against the {checks['eval_case_ids']} DEV and TEST case ids of the NIST and "
        "ISO 27001 + CWE splits. A training section that matches any check (in its id or "
        "text) is dropped everywhere: as an anchor and from every topic text.",
        "",
        *table(
            ["rule", "what must not appear", "checks"],
            [[r, rules[r], checks["checks_by_rule"][r]] for r in sorted(rules)],
        ),
        "",
        f"Long titles checked: {long_titles}. Rule a (only training standards) holds by "
        "construction. Topic names are OpenCRE's own text and are not checked against titles.",
        "",
        *table(["standard", "section id", "rule", "eval case"], rows),
        "",
    ]


def short_titles_section(manifest: dict[str, Any]) -> list[str]:
    """Counts of short (1 to 3 word) eval titles found in training text; never the titles."""
    summary = manifest["leakage_checks"]["short_titles_counted"]
    rows = [[n, s["titles"], s["found"], s["occurrences"]] for n, s in summary.items()]
    return [
        "## Short titles (counted, not filtered)",
        "",
        "Eval titles of 1 to 3 words are generic phrases, so they are not filtered. Counts "
        "over the kept training section texts, any case:",
        "",
        *table(["eval standard", "short titles", "found in training text", "occurrences"], rows),
        "",
    ]


def files_section(manifest: dict[str, Any]) -> list[str]:
    """Size, line count and SHA-256 of the two data files, and their formats."""
    rows = [
        [f"`step6/data/{n}`", e["lines"], e["bytes"], f"`{e['sha256']}`"]
        for n, e in manifest["files"].items()
    ]
    return [
        "## Files",
        "",
        *table(["file", "lines", "bytes", "SHA-256"], rows),
        "",
        f"`step6/data/{MANIFEST_FILE}` holds these hashes, the counts above and the date.",
        "",
        f"- `{PAIRS_FILE}`: one line per pair, sorted by (split, standard, section_id, "
        'cre_id): `{"split": "train"|"val", "standard", "section_id", "anchor", "cre_id", '
        '"gold_cre_ids"}`. `anchor` is the section text; `gold_cre_ids` are all its expert topics.',
        f'- `{TOPICS_FILE}`: one line per topic, sorted by cre_id: `{{"cre_id", "name", '
        '"parent_cre_ids", "sections": [{"standard", "section_id", "text"}]}`, the topic\'s '
        "expert-linked training sections after the leakage filters, sorted by (standard, "
        "section_id).",
        "",
    ]


def render_report(manifest: dict[str, Any], drops: list[Drop]) -> str:
    """The whole docs/STEP6-DATA.md text."""
    lines = [
        "# Step 6 training data",
        "",
        f"_Generated by `{COMMAND}`; do not edit._",
        "",
        f"Built on {manifest['date']} from `data/processed/sections.jsonl` and "
        "`data/processed/topics.jsonl`. The case ids of `splits/nist-800-53-v5.json` and "
        "`splits/pool-iso-27001-cwe.json` (DEV and TEST) are read for the leakage filters "
        "only; nothing is scored.",
        "",
        "A pair is (the text of one section of a training standard → one of its expert "
        "(`Linked To`) topics); a section with n expert topics gives n pairs. Automatic links "
        "are not used. Rules: `compliance_mapper/training_pairs.py`.",
        "",
    ]
    lines += standards_section(manifest)
    lines += validation_section(manifest)
    lines += drops_section(manifest, drops)
    lines += short_titles_section(manifest)
    lines += files_section(manifest)
    return "\n".join(lines)


def build(
    sections: list[Section], topics: list[Topic], case_ids: list[str], today: str
) -> tuple[dict[str, str], str]:
    """Return ({data file name: text}, report text). Pure: reads and writes nothing.

    Raises ValueError if a pair names an unknown topic or if an eval case id would be
    written to a data file.
    """
    titles = eval_titles(case_ids, case_section_texts(case_ids, sections))
    checks = leak_checks(case_ids, titles)
    standards = training_standards(sections)
    candidates = [s for s in sections if s.standard_name in standards and is_pair_source(s)]
    kept, drops = filter_sections(candidates, checks)
    anchors, id_only = split_id_only(kept)
    validation = select_validation_standards(dict.fromkeys(standards, 0) | pair_counts(anchors))
    pairs = pair_rows(anchors, validation)
    topic_data = topic_rows(topics, kept)
    unknown = {p["cre_id"] for p in pairs} - {t["cre_id"] for t in topic_data}
    if unknown:
        raise ValueError(f"pairs name topics missing from topics.jsonl: {sorted(unknown)}")
    texts = {PAIRS_FILE: jsonl_text(pairs), TOPICS_FILE: jsonl_text(topic_data)}
    present = {s.standard_name for s in sections}
    manifest = build_manifest(
        today=today,
        standards=standards,
        other_standards=sorted(present - set(standards) - EXCLUDED_STANDARDS),
        validation=validation,
        per_standard=per_standard_counts(
            kept, anchors, id_only, drops, automatic_link_counts(sections, standards), validation
        ),
        topics=topic_data,
        drops=drops,
        id_only=id_only_rows(id_only),
        checks=checks,
        case_ids=case_ids,
        titles=titles,
        kept_texts=[s.section_text for s in kept],
        files={name: file_entry(text) for name, text in texts.items()},
    )
    texts[MANIFEST_FILE] = json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    for name, text in texts.items():
        if case_ids_in(text, case_ids):
            raise ValueError(f"{name} would contain an eval case id; nothing written")
    return texts, render_report(manifest, drops)


def main() -> None:
    """Read the processed data and split files, build everything, write it, print a summary."""
    texts, report = build(
        read_sections(SECTIONS_JSONL),
        read_topics(TOPICS_JSONL),
        all_case_ids(SPLIT_FILES),
        date.today().isoformat(),
    )
    STEP6_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (STEP6_DATA_DIR / name).write_bytes(text.encode("utf-8"))
    REPORT_MD.write_bytes(report.encode("utf-8"))
    manifest = json.loads(texts[MANIFEST_FILE])
    totals = manifest["totals"]
    print(f"wrote {STEP6_DATA_DIR.relative_to(REPO_ROOT)}/ and {REPORT_MD.relative_to(REPO_ROOT)}")
    print(f"train pairs {totals['train']['pairs']}, val pairs {totals['val']['pairs']}")
    print(f"validation: {', '.join(manifest['validation']['standards'])}")
    print(f"id-only anchors: {totals['id_only_anchor_sections']} sections")
    print(f"leakage drops: {totals['dropped_sections']} sections {manifest['drops']['by_rule']}")


if __name__ == "__main__":
    main()
