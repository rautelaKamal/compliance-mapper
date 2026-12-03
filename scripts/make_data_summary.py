"""Generate docs/data-summary.md from the normalized data, so every number is reproducible.

Reads data/processed/topics.jsonl and sections.jsonl (the contract files) for all counts
of topics, sections and links, and data/processed/ingest-report.json (written by
scripts/normalize_opencre.py) for what the JSONL cannot hold: fetch dates, duplicate and
collision counts, and the completeness checks.

    uv run python -m scripts.make_data_summary
"""

import json
from collections import Counter
from pathlib import Path
from typing import Any

from compliance_mapper.config import DOCS_DIR, PROCESSED_DIR, SECTIONS_JSONL, TOPICS_JSONL
from compliance_mapper.records import EXPERT_LINK, Section, read_sections, read_topics
from compliance_mapper.restricted import OMITTED, public_id

AUTO_LINK = "Automatically linked to"
REPORT_JSON = PROCESSED_DIR / "ingest-report.json"
SUMMARY_MD = DOCS_DIR / "data-summary.md"


def standard_stats(sections: list[Section]) -> dict[str, int]:
    """Count sections, expert/automatic links and empty texts for one standard's sections."""
    link_types = Counter(link.link_type for s in sections for link in s.links)
    return {
        "sections": len(sections),
        "with_expert_link": sum(1 for s in sections if s.expert_cre_ids()),
        "expert_links": link_types[EXPERT_LINK],
        "automatic_links": link_types[AUTO_LINK],
        "other_links": sum(n for t, n in link_types.items() if t not in (EXPERT_LINK, AUTO_LINK)),
        "empty_text": sum(1 for s in sections if not s.section_text.strip()),
        "expert_eval_cases": sum(1 for s in sections if s.expert_cre_ids() and s.section_text),
    }


def stats_by_standard(sections: list[Section]) -> dict[str, dict[str, int]]:
    """Group sections by standard name and compute standard_stats for each, sorted by name."""
    grouped: dict[str, list[Section]] = {}
    for section in sections:
        grouped.setdefault(section.standard_name, []).append(section)
    return {name: standard_stats(grouped[name]) for name in sorted(grouped)}


def table(header: list[str], rows: list[list[Any]]) -> list[str]:
    """Render a Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def per_standard_lines(stats: dict[str, dict[str, int]]) -> list[str]:
    """Render the per-standard table plus a totals row."""
    keys = [
        "sections",
        "with_expert_link",
        "expert_links",
        "automatic_links",
        "other_links",
        "empty_text",
        "expert_eval_cases",
    ]
    header = [
        "standard",
        "sections",
        "sections with ≥1 expert link",
        "expert links (`Linked To`)",
        "automatic links",
        "other link types",
        "sections with empty text",
        "eval cases (expert link + non-empty text)",
    ]
    rows: list[list[Any]] = [[name] + [s[k] for k in keys] for name, s in stats.items()]
    rows.append(["**total**"] + [sum(s[k] for s in stats.values()) for k in keys])
    return table(header, rows)


def topic_lines(topics_count: int, with_parent: int, roots: int, with_related: int) -> list[str]:
    """Render the topics paragraph."""
    return [
        f"- topics (CREs): **{topics_count}**",
        f"- topics with ≥1 parent: {with_parent}; root topics (no parent): {roots}",
        f"- topics with ≥1 `Related` topic: {with_related}",
        "- topics with a description: 0 (OpenCRE CREs have no description field)",
    ]


def duplicate_lines(report: dict[str, Any]) -> list[str]:
    """Render the duplicate-merging and collision paragraph from the ingest report."""
    dup = report["duplicates"]
    lines = [
        f"- raw docs on standard pages: {report['raw_docs_on_standard_pages']}; "
        f"repeated doc ids dropped (same doc on two pages): {report['raw_doc_repeats_dropped']}",
        f"- exact duplicates merged (same standard + section_id + text, links unioned): "
        f"{dup['duplicate_rows_merged']} rows {dup['duplicate_rows_merged_by_standard']}",
        f"- remaining collisions (same standard + section_id, different text): "
        f"**{dup['collision_keys']}** keys covering {dup['collision_rows_renamed']} rows. "
        "Workaround (not in the contract): each such row's section_id becomes "
        "`<section_id> <section_text>` so no section is lost; listed below",
        f"- rows still clashing after that rename, dropped: {dup['unresolved_rows_dropped']}",
    ]
    by_standard = Counter(c["standard_name"] for c in dup["collisions"])
    for name, n in sorted(by_standard.items()):
        lines.append(f"  - {name}: {n} keys")
    return lines


def check_lines(report: dict[str, Any]) -> list[str]:
    """Render the completeness checks (fields, doctypes, missing CREs, link cross-check, CSV)."""
    cross = report["link_cross_check"]
    csv_check = report["cre_csv"]
    return [
        f"- CREs listed by `/all_cres`: {report['cres_listed_by_all_cres']} over "
        f"{report['all_cres_total_pages']} pages; fetched by `/id/` because missing there: "
        f"{report['cres_fetched_by_id']}; repeats dropped: {report['cre_repeats_dropped']}",
        f"- `/standard/<name>` total_pages per standard: {report['standard_total_pages']}",
        f"- CRE fields beyond doctype/id/name/tags/links:{report['cre_extra_fields'] or 'none'}",
        f"- CREs lacking a known field: {report['cre_missing_fields'] or 'none'}",
        f"- CRE link types (target doctype / ltype): {report['cre_link_types']}",
        f"- doctypes on standard pages: {report['doctypes_on_standard_pages']}",
        f"- section fields beyond the contract's list: {report['section_extra_fields'] or 'none'}"
        f"; per standard: {report['section_extra_fields_by_standard']} (not used by the "
        "contract)",
        f"- sections lacking a known field: {report['section_missing_fields'] or 'none'}",
        f"- section link types (target doctype / ltype): {report['section_link_types']}",
        f"- CRE ids linked from sections but missing from topics: "
        f"{len(report['linked_cre_ids_missing_from_topics'])}",
        f"- link cross-check (both directions), unique (doc id, CRE id, link type): standard pages "
        f"{cross['from_standard_pages']}, `/all_cres` {cross['from_all_cres']}, in both "
        f"{cross['in_both']}, only on standard pages {cross['only_standard_pages']} "
        f"{cross['only_standard_pages_by_ltype']}, only in `/all_cres` {cross['only_all_cres']} "
        f"{cross['only_all_cres_by_ltype']}",
        f"- `/cre_csv`: rows with any `standard|...` column filled: "
        f"{csv_check['rows_with_standard_columns_filled']}; CRE ids {csv_check['cre_ids']} "
        f"(not in topics: {csv_check['cre_ids_not_in_topics']}, topics not in CSV: "
        f"{csv_check['topics_not_in_csv']}); parent→child pairs CSV "
        f"{csv_check['parent_pairs_csv']}, API {csv_check['parent_pairs_api']}, in both "
        f"{csv_check['parent_pairs_in_both']}",
    ]


def cross_check_table(report: dict[str, Any]) -> list[str]:
    """Render the per-standard link cross-check table."""
    per = report["link_cross_check"]["per_standard"]
    keys = ["from_standard_pages", "from_all_cres", "in_both", "only_standard_pages"]
    keys.append("only_all_cres")
    rows = [[name] + [per[name][k] for k in keys] for name in sorted(per)]
    return table(["standard", *keys], rows)


def collision_list(report: dict[str, Any]) -> list[str]:
    """List every collision key with the section_ids its rows were given.

    A new section_id repeats the section's text, so for a restricted standard
    (compliance_mapper/restricted.py) only the plain id before the text is shown.
    """
    rows = [
        [
            c["standard_name"],
            f"`{c['section_id']}`",
            c["rows"],
            "<br>".join(
                f"`{public_id(c['standard_name'], new_id)}`" for new_id in c["new_section_ids"]
            ),
        ]
        for c in report["duplicates"]["collisions"]
    ]
    if not rows:
        return ["None."]
    note = f"Ids of ISO 27001, Cloud Controls Matrix and ETSI show `{OMITTED}` for their text."
    return [note, "", *table(["standard", "shared section_id", "rows", "new section_ids"], rows)]


def definition_lines(sections: list[Section], report: dict[str, Any]) -> list[str]:
    """The shared definitions of 'link', 'expert link' and 'case', with their counts.

    The same definitions are used in docs/WEEK-1-RESULTS.md and the README, so the numbers
    in all three documents mean the same thing.
    """
    links = [x for s in sections for x in s.links]
    n_expert = sum(1 for x in links if x.link_type == EXPERT_LINK)
    n_cases = sum(1 for s in sections if s.section_text.strip() and s.expert_cre_ids())
    both = report["link_cross_check"]["in_both"]
    return [
        "## Definitions (used in every doc)",
        "",
        f"- **Section–topic link**: one (section, topic, link type) triple. There are "
        f"**{len(links)}**: **{n_expert} expert** (`Linked To`) + "
        f"**{len(links) - n_expert} automatic** (`Automatically linked to`).",
        f"- **Both API directions agree**: the same {both} triples are seen on the standard "
        "pages (section → topic) and in `/all_cres` (topic → section). This is a "
        "cross-check of one set of links, not two sets: nothing is counted twice.",
        f"- **Case** (eval question): a section with non-empty text and at least one expert "
        f"link: **{n_cases}** in total. Its gold topics are its expert links only; "
        "automatic links are never gold.",
    ]


def render(report: dict[str, Any], topics_path: Path, sections_path: Path) -> str:
    """Build the whole Markdown document from the JSONL files and the ingest report."""
    topics = read_topics(topics_path)
    sections = read_sections(sections_path)
    stats = stats_by_standard(sections)
    fetch = report["fetch"]
    not_crawled = report["standards_not_crawled"]
    lines = [
        "# OpenCRE data summary",
        "",
        "_Generated by `scripts/make_data_summary.py` from `data/processed/topics.jsonl`, "
        "`data/processed/sections.jsonl` and `data/processed/ingest-report.json` "
        "(written by `scripts/normalize_opencre.py`). Do not edit by hand; re-run "
        "`uv run python -m scripts.make_data_summary`._",
        "",
        f"Fetched from opencre.org between {fetch['first_fetch']} and {fetch['last_fetch']} "
        f"(UTC, {fetch['files']} cached files).",
        "",
        *definition_lines(sections, report),
        "",
        "## Topics",
        "",
        *topic_lines(
            len(topics),
            sum(1 for t in topics if t.parent_cre_ids),
            sum(1 for t in topics if not t.parent_cre_ids),
            sum(1 for t in topics if t.related_cre_ids),
        ),
        "",
        "## Standards",
        "",
        f"`/rest/v1/standards` lists {len(report['standards_listed'])} names; "
        f"{len(stats)} have sections in sections.jsonl.",
        "",
    ]
    for name, info in sorted(not_crawled.items()):
        lines.append(f"- not crawled: `{name}` — {json.dumps(info, sort_keys=True)}")
    lines += ["", *per_standard_lines(stats), "", "## Duplicates and collisions", ""]
    lines += duplicate_lines(report)
    lines += ["", *collision_list(report), "", "## Completeness checks", ""]
    lines += check_lines(report)
    lines += ["", "### Link cross-check per standard", "", *cross_check_table(report), ""]
    return "\n".join(lines)


def main() -> None:
    """Write docs/data-summary.md."""
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    SUMMARY_MD.write_text(render(report, TOPICS_JSONL, SECTIONS_JSONL), encoding="utf-8")
    print(f"wrote {SUMMARY_MD}")


if __name__ == "__main__":
    main()
