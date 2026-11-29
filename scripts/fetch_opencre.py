"""Crawl OpenCRE into data/raw/: standards list, all CRE pages, the CRE CSV, every
standard's pages, and any single CRE a section links to that all_cres did not return.

Resumable: files already on disk are not fetched again unless --refresh is given.

    uv run python -m scripts.fetch_opencre [--refresh] [--standard NAME ...]
"""

import argparse
import json
import sys
import urllib.error
from pathlib import Path
from typing import Any

from compliance_mapper import opencre_client as oc
from compliance_mapper.config import RAW_DIR
from compliance_mapper.normalize import cre_ids_in_pages, missing_cre_ids, section_link_cre_ids

STATUS_FILE_NAME = "crawl-status.json"


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Read the command-line flags."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="ignore the cache, refetch all")
    parser.add_argument(
        "--standard", action="append", default=None, help="only crawl this standard (repeatable)"
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    return parser.parse_args(argv)


def print_note(message: str) -> None:
    """Print a retry notice to stderr straight away, so a slow crawl explains itself."""
    print(message, file=sys.stderr, flush=True)


def check_unique_slugs(names: list[str]) -> None:
    """Stop if two standard names map to the same cache folder (they would overwrite)."""
    slugs = [oc.slugify(n) for n in names]
    if len(set(slugs)) != len(slugs):
        raise SystemExit(f"standard names collide after slugify: {sorted(slugs)}")


def crawl_standard(
    raw_dir: Path, name: str, get: oc.FetchFn, refresh: bool
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch all pages of one standard; return the pages and a status record.

    A 4xx answer (OpenCRE answers 404 for the 'OpenCRE' entry) is recorded instead of
    stopping the whole crawl.
    """
    try:
        pages = oc.fetch_standard_pages(raw_dir, name, get, refresh)
    except urllib.error.HTTPError as error:
        if oc.is_retryable(error):
            raise
        body = error.read().decode("utf-8", "replace")[:200]
        return [], {"status": "error", "http_status": error.code, "body": body}
    return pages, {"status": "ok", "pages": len(pages)}


def main(argv: list[str]) -> None:
    """Run the crawl in a fixed order and write data/raw/crawl-status.json at the end."""
    args = parse_args(argv)
    raw_dir: Path = args.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    fetcher = oc.PoliteFetcher(note=print_note)
    get = fetcher.get

    names: list[str] = oc.cached_json(
        raw_dir, oc.standards_path(raw_dir), oc.standards_url(), get, args.refresh
    )
    check_unique_slugs(names)
    print(f"standards listed: {len(names)}")

    cre_pages = oc.fetch_all_cre_pages(raw_dir, get, args.refresh)
    print(f"all_cres pages: {len(cre_pages)}")

    oc.cached_get(raw_dir, oc.cre_csv_path(raw_dir), oc.cre_csv_url(), get, args.refresh)
    print("cre_csv: cached")

    wanted = args.standard or names
    status: dict[str, Any] = {}
    all_standard_pages: list[dict[str, Any]] = []
    for name in wanted:
        pages, status[name] = crawl_standard(raw_dir, name, get, args.refresh)
        all_standard_pages.extend(pages)
        print(f"standard {name!r}: {status[name]}", flush=True)

    # CREs that sections link to but all_cres did not return: fetch them one by one.
    linked = section_link_cre_ids(all_standard_pages)
    missing = missing_cre_ids(linked, cre_ids_in_pages(cre_pages))
    single: dict[str, Any] = {}
    for cre_id in missing:
        try:
            oc.cached_get(raw_dir, oc.cre_path(raw_dir, cre_id), oc.cre_url(cre_id), get, False)
            single[cre_id] = "ok"
        except urllib.error.HTTPError as error:
            single[cre_id] = f"HTTP {error.code}"
    print(f"CREs linked from sections but missing from all_cres: {len(missing)}")

    report = {"standards": status, "missing_cres_fetched_by_id": single}
    (raw_dir / STATUS_FILE_NAME).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"network requests this run: {fetcher.request_count}")


if __name__ == "__main__":
    main(sys.argv[1:])
