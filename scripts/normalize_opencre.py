"""Turn the raw OpenCRE cache (data/raw/) into the JSONL contract files, offline.

Writes data/processed/topics.jsonl, data/processed/sections.jsonl and
data/processed/ingest-report.json (duplicate/collision counts, fetch dates and the
completeness checks; docs/data-summary.md is generated from these three files).

    uv run python -m scripts.normalize_opencre
"""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from compliance_mapper import normalize as nz
from compliance_mapper import opencre_client as oc
from compliance_mapper.config import PROCESSED_DIR, RAW_DIR, SECTIONS_JSONL, TOPICS_JSONL
from compliance_mapper.records import write_jsonl

REPORT_JSON = PROCESSED_DIR / "ingest-report.json"


def read_json(path: Path) -> Any:
    """Read one cached JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def read_paged(page_path: Callable[[int], Path]) -> list[dict[str, Any]]:
    """Read pages 1..total_pages from the cache, failing loudly if one is missing.

    page_path(n) gives the cache file of page n. A missing page means the crawl did not
    finish; normalizing half a standard would quietly shrink the test set, so we stop.
    """
    first = read_json(page_path(1))
    pages = [first]
    for page in range(2, oc.total_pages_of(first) + 1):
        path = page_path(page)
        if not path.exists():
            raise SystemExit(f"missing cached page {path}; re-run scripts.fetch_opencre")
        pages.append(read_json(path))
    return pages


def read_standard_pages(raw_dir: Path, name: str) -> list[dict[str, Any]]:
    """Read every cached page of one standard."""
    return read_paged(lambda page: oc.standard_page_path(raw_dir, name, page))


def read_single_cres(raw_dir: Path) -> list[dict[str, Any]]:
    """Read CREs fetched one by one via /id/<cre_id> (those all_cres did not list)."""
    folder = raw_dir / "id"
    if not folder.exists():
        return []
    return [read_json(path)["data"] for path in sorted(folder.glob("*.json"))]


def latest_fetch_dates(raw_dir: Path) -> dict[str, str]:
    """Return the earliest and latest fetch time of the files currently in the cache.

    Uses the last log entry per file, so a --refresh run moves the dates forward.
    """
    log_path = raw_dir / oc.FETCH_LOG_NAME
    latest: dict[str, str] = {}
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            latest[entry["path"]] = entry["fetched_at"]
    times = sorted(latest.values())
    return {"first_fetch": times[0], "last_fetch": times[-1], "files": str(len(latest))}


def page_counts(raw_dir: Path, names: list[str]) -> dict[str, int]:
    """Return total_pages per standard as reported by its cached first page."""
    return {
        name: oc.total_pages_of(read_json(oc.standard_page_path(raw_dir, name, 1)))
        for name in names
    }


def main(raw_dir: Path = RAW_DIR) -> None:
    """Read the cache, normalize, run the checks, write the JSONL files and the report."""
    names: list[str] = read_json(oc.standards_path(raw_dir))
    status: dict[str, Any] = read_json(raw_dir / "crawl-status.json")["standards"]
    crawled = [n for n in names if status.get(n, {}).get("status") == "ok"]
    not_crawled = {n: status.get(n, {"status": "not attempted"}) for n in names if n not in crawled}

    cre_pages = read_paged(lambda page: oc.all_cres_page_path(raw_dir, page))
    listed_cres = nz.cres_in_pages(cre_pages)
    single_cres = read_single_cres(raw_dir)
    cres, cre_repeats = nz.unique_cres(listed_cres + single_cres)
    topics = nz.normalize_topics(cres)

    raw_docs = [
        doc for n in crawled for doc in nz.docs_in_standard_pages(read_standard_pages(raw_dir, n))
    ]
    docs, doc_repeats = nz.unique_docs(raw_docs)
    section_docs = [d for d in docs if d.get("doctype") == nz.STANDARD_DOCTYPE]
    sections, merge_stats = nz.merge_duplicate_sections(
        nz.normalize_section(d) for d in section_docs
    )

    topic_ids = {t["cre_id"] for t in topics}
    linked_ids = {link["cre_id"] for s in sections for link in s["links"]}
    csv_pairs, csv_ids, csv_standard_rows = nz.csv_parent_pairs(
        oc.cre_csv_path(raw_dir).read_text(encoding="utf-8")
    )
    api_pairs = nz.api_parent_pairs(topics)

    report: dict[str, Any] = {
        "fetch": latest_fetch_dates(raw_dir),
        "standards_listed": names,
        "standards_not_crawled": not_crawled,
        "standard_total_pages": page_counts(raw_dir, crawled),
        "all_cres_total_pages": oc.total_pages_of(cre_pages[0]),
        "cres_listed_by_all_cres": len(listed_cres),
        "cres_fetched_by_id": len(single_cres),
        "cre_repeats_dropped": cre_repeats,
        "cre_extra_fields": nz.extra_fields(cres, nz.KNOWN_CRE_FIELDS),
        "cre_missing_fields": nz.missing_fields(cres, nz.KNOWN_CRE_FIELDS),
        "cre_link_types": nz.link_type_counts(cres),
        "raw_docs_on_standard_pages": len(raw_docs),
        "raw_doc_repeats_dropped": doc_repeats,
        "doctypes_on_standard_pages": nz.doctype_counts(docs),
        "section_extra_fields": nz.extra_fields(section_docs, nz.KNOWN_SECTION_FIELDS),
        "section_extra_fields_by_standard": nz.extra_fields_by_standard(
            section_docs, nz.KNOWN_SECTION_FIELDS
        ),
        "section_missing_fields": nz.missing_fields(section_docs, nz.KNOWN_SECTION_FIELDS),
        "section_link_types": nz.link_type_counts(section_docs),
        "duplicates": merge_stats,
        "linked_cre_ids_missing_from_topics": nz.missing_cre_ids(linked_ids, topic_ids),
        "link_cross_check": nz.link_cross_check(
            nz.links_from_sections(section_docs),
            nz.links_from_cres(cres, set(crawled)),
            crawled,
        ),
        "cre_csv": {
            "rows_with_standard_columns_filled": csv_standard_rows,
            "cre_ids": len(csv_ids),
            "cre_ids_not_in_topics": len(csv_ids - topic_ids),
            "topics_not_in_csv": len(topic_ids - csv_ids),
            "parent_pairs_csv": len(csv_pairs),
            "parent_pairs_api": len(api_pairs),
            "parent_pairs_in_both": len(csv_pairs & api_pairs),
        },
    }

    write_jsonl(TOPICS_JSONL, topics)
    write_jsonl(SECTIONS_JSONL, sections)
    REPORT_JSON.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"topics: {len(topics)}  sections: {len(sections)}")
    print(f"collision keys renamed: {merge_stats['collision_keys']}")
    print(f"wrote {TOPICS_JSONL}, {SECTIONS_JSONL}, {REPORT_JSON}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RAW_DIR)
