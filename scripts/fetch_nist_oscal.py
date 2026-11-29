"""Fetch the official NIST SP 800-53 Rev 5 OSCAL catalog and extract control statements.

Run: uv run python -m scripts.fetch_nist_oscal [--refresh]

- Downloads the catalog JSON from usnistgov/oscal-content at the pinned commit
  (compliance_mapper.nist_oscal.OSCAL_COMMIT) into data/raw/oscal/<commit>/, once.
- Records URL, commit, fetch time and SHA-256 in data/raw/oscal/<commit>/fetch.json.
- Writes data/processed/nist_statements.jsonl (one row per control/enhancement).
- Prints how many of our NIST eval cases join to a statement by control id.
The statements are query text only: nothing here touches the database or topic text.
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime

from compliance_mapper import config
from compliance_mapper.eval_cases import build_eval_cases
from compliance_mapper.nist_oscal import (
    OSCAL_COMMIT,
    catalog_url,
    oscal_control_id,
    statements_by_control,
)
from compliance_mapper.opencre_client import cached_get, http_get
from compliance_mapper.records import read_sections, write_jsonl

NIST = "NIST 800-53 v5"
STATEMENTS_JSONL = config.PROCESSED_DIR / "nist_statements.jsonl"


def main() -> int:
    """Fetch (or reuse) the catalog, write the statements file, print the join counts."""
    parser = argparse.ArgumentParser(description="Fetch NIST 800-53 Rev 5 OSCAL statements")
    parser.add_argument("--refresh", action="store_true", help="re-download even if cached")
    args = parser.parse_args()

    raw_dir = config.RAW_DIR / "oscal" / OSCAL_COMMIT
    catalog_path = raw_dir / "NIST_SP-800-53_rev5_catalog.json"
    meta_path = raw_dir / "fetch.json"
    was_cached = catalog_path.exists() and not args.refresh
    body = cached_get(raw_dir, catalog_path, catalog_url(), http_get, args.refresh)
    if not was_cached or not meta_path.exists():
        meta = {
            "url": catalog_url(),
            "commit": OSCAL_COMMIT,
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "sha256": hashlib.sha256(body).hexdigest(),
            "bytes": len(body),
        }
        meta_path.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    catalog = json.loads(body)
    rows = statements_by_control(catalog)
    write_jsonl(STATEMENTS_JSONL, rows)
    by_id = {r["control_id"]: r for r in rows}

    cases = build_eval_cases(read_sections(config.SECTIONS_JSONL), NIST)
    ids = [oscal_control_id(c.section_id) for c in cases]
    joined = [i for i in ids if i in by_id and by_id[i]["statement"]]
    no_id = sum(1 for i in ids if i is None)
    missing = sorted(i for i in ids if i is not None and i not in by_id)
    withdrawn = sorted(i for i in ids if i is not None and i in by_id and not by_id[i]["statement"])

    print(f"catalog {meta['url']}")
    print(f"commit {meta['commit']}  fetched {meta['fetched_at']}  sha256 {meta['sha256']}")
    n_with_statement = sum(1 for r in rows if r["statement"])
    print(f"controls+enhancements: {len(rows)}  with a statement: {n_with_statement}")
    print(f"NIST cases: {len(cases)}  joined to a statement: {len(joined)}")
    print(f"  no NIST id in section id: {no_id}  id not in catalog: {missing}")
    print(f"  in catalog but no statement (withdrawn): {withdrawn}")
    print(f"wrote {STATEMENTS_JSONL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
