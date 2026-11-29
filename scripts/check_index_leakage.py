"""Check the real index: no NIST title or OSCAL statement line inside the NIST-excluded variant.

Run: uv run python -m scripts.check_index_leakage [--model BAAI/bge-m3]

Reads the stored topic texts of variant 'exclude:NIST 800-53 v5' from Postgres, the NIST
titles from data/processed/sections.jsonl and the statements from
data/processed/nist_statements.jsonl. Exits with status 1 if any NIST text is found.
As a positive control it runs the same detector on topic texts built WITHOUT exclusion,
which must find NIST titles (otherwise the check would be meaningless).
"""

import argparse

from compliance_mapper import config
from compliance_mapper.db import connect
from compliance_mapper.index_check import find_held_out_text, statement_lines
from compliance_mapper.nist_oscal import read_statements
from compliance_mapper.records import read_sections, read_topics
from compliance_mapper.topic_text import build_topic_text, sections_by_topic, variant_name

NIST = "NIST 800-53 v5"


def main() -> int:
    """Run the check and the positive control; print counts; return 1 on any leak."""
    parser = argparse.ArgumentParser(description="Check the NIST-excluded index for NIST text")
    parser.add_argument("--model", default=config.embed_model_name())
    args = parser.parse_args()

    sections = read_sections(config.SECTIONS_JSONL)
    titles = [s.section_text for s in sections if s.standard_name == NIST]
    lines = statement_lines(
        read_statements(config.PROCESSED_DIR / "nist_statements.jsonl").values()
    )
    with connect() as conn:
        rows = conn.execute(
            "SELECT cre_id, topic_text FROM topic_embeddings WHERE variant = %s AND model = %s",
            (variant_name(NIST), args.model),
        ).fetchall()
    stored = {cre_id: text for cre_id, text in rows}
    if not stored:
        print(f"no rows for variant {variant_name(NIST)!r} and model {args.model!r}")
        return 1

    found = find_held_out_text(stored, titles + lines)
    grouped = sections_by_topic(sections)
    topics = read_topics(config.TOPICS_JSONL)
    leaky = {t.cre_id: build_topic_text(t, grouped.get(t.cre_id, []), "") for t in topics}
    control = find_held_out_text(leaky, titles)

    print(f"variant {variant_name(NIST)!r}, model {args.model!r}: {len(stored)} topic texts")
    print(f"checked {len(titles)} NIST titles and {len(lines)} statement lines (>= 6 words)")
    print(f"NIST text found in the index: {len(found)}")
    for cre_id, text in found[:10]:
        print(f"  LEAK {cre_id}: {text[:90]}")
    print(f"positive control (no exclusion): {len({t for _, t in control})} NIST titles found")
    if not control:
        print("positive control FAILED: the detector found nothing even without exclusion")
        return 1
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
