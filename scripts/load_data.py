"""Load data/processed/topics.jsonl and sections.jsonl into Postgres, then print row counts.

Usage: uv run python -m scripts.load_data [--topics PATH] [--sections PATH]
Run scripts.migrate first. Safe to re-run: the tables end up with the same contents.
"""

import argparse
from pathlib import Path

from compliance_mapper.config import SECTIONS_JSONL, TOPICS_JSONL
from compliance_mapper.db import connect
from compliance_mapper.loader import load_records
from compliance_mapper.records import read_sections, read_topics


def parse_args() -> argparse.Namespace:
    """Read the two input file paths (defaults: data/processed/*.jsonl)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topics", type=Path, default=TOPICS_JSONL)
    parser.add_argument("--sections", type=Path, default=SECTIONS_JSONL)
    return parser.parse_args()


def main() -> None:
    """Read the JSONL files, load them in one transaction and print the table row counts."""
    args = parse_args()
    topics = read_topics(args.topics)
    sections = read_sections(args.sections)
    print(f"read {len(topics)} topics from {args.topics}")
    print(f"read {len(sections)} sections from {args.sections}")
    with connect() as conn:
        counts = load_records(conn, topics, sections)
    for table, count in counts.items():
        print(f"{table}: {count} rows")


if __name__ == "__main__":
    main()
