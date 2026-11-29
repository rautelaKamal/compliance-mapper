"""The held-out standard's text must never be inside the search index.

The DB test fails if any NIST title or NIST statement line is stored as topic text in
the 'exclude:NIST 800-53 v5' variant. A positive control shows the detector really
finds NIST text when exclusion is switched off, so the check cannot pass vacuously.
"""

import pytest

from compliance_mapper.db import Connection
from compliance_mapper.embed_topics import embed_variant
from compliance_mapper.embedding import FakeEmbedder
from compliance_mapper.index_check import find_held_out_text, statement_lines
from compliance_mapper.records import Section, Topic
from compliance_mapper.topic_text import build_topic_text, sections_by_topic

NIST = "NIST 800-53 v5"
# Statement lines a NIST query may contain (made up, OSCAL style).
STATEMENTS = [
    "Uniquely identify and authenticate organizational users and processes acting for users.\n"
    "a. Protect information at rest using cryptographic mechanisms.",
    "Short line.",
]


def test_statement_lines_keep_only_long_lines() -> None:
    lines = statement_lines(STATEMENTS, min_words=6)
    assert lines == [
        "Uniquely identify and authenticate organizational users and processes acting for users.",
        "a. Protect information at rest using cryptographic mechanisms.",
    ]


def test_find_held_out_text_is_case_insensitive_and_reports_where() -> None:
    texts = {"1": "Topic\nSC-28 protection of information at rest", "2": "Clean topic"}
    found = find_held_out_text(texts, ["SC-28 PROTECTION OF INFORMATION AT REST", "  "])
    assert found == [("1", "sc-28 protection of information at rest")]


@pytest.mark.db
def test_no_nist_text_in_the_nist_excluded_index(
    loaded_db: Connection, tiny_topics: list[Topic], tiny_sections: list[Section]
) -> None:
    embed_variant(loaded_db, FakeEmbedder(), "fake", NIST, batch_size=2)
    rows = loaded_db.execute(
        "SELECT cre_id, topic_text FROM topic_embeddings WHERE variant = %s AND model = %s",
        (f"exclude:{NIST}", "fake"),
    ).fetchall()
    stored = {cre_id: text for cre_id, text in rows}
    nist_titles = [s.section_text for s in tiny_sections if s.standard_name == NIST]
    held_out = nist_titles + statement_lines(STATEMENTS)
    assert nist_titles  # the fixture really has NIST sections that could leak
    assert find_held_out_text(stored, held_out) == []

    # Positive control: the same detector on a build WITHOUT exclusion finds NIST titles.
    grouped = sections_by_topic(tiny_sections)
    leaky = {t.cre_id: build_topic_text(t, grouped.get(t.cre_id, []), "") for t in tiny_topics}
    assert find_held_out_text(leaky, nist_titles)
