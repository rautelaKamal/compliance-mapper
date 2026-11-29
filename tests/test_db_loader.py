"""Loader: JSONL records -> tables, idempotent, one transaction, loud on bad links."""

from dataclasses import replace
from typing import Any

import pytest

from compliance_mapper.db import Connection
from compliance_mapper.embed_topics import embed_variant
from compliance_mapper.embedding import FakeEmbedder
from compliance_mapper.loader import fetch_sections, fetch_topics, load_records
from compliance_mapper.records import Link, Section, Topic

pytestmark = pytest.mark.db


def snapshot(conn: Connection) -> dict[str, list[tuple[Any, ...]]]:
    """Return the full, sorted contents of the three loaded tables."""
    return {
        "topics": conn.execute("SELECT * FROM topics ORDER BY cre_id").fetchall(),
        "sections": conn.execute(
            "SELECT standard_name, section_id, section_text, hyperlink "
            "FROM standard_sections ORDER BY 1, 2"
        ).fetchall(),
        "links": conn.execute("SELECT * FROM section_topic_links ORDER BY 1, 2, 3, 4").fetchall(),
    }


def test_load_counts(
    db: Connection, tiny_topics: list[Topic], tiny_sections: list[Section]
) -> None:
    counts = load_records(db, tiny_topics, tiny_sections)
    expected_links = sum(len(s.links) for s in tiny_sections)
    assert counts == {"topics": 5, "standard_sections": 9, "section_topic_links": expected_links}
    assert expected_links == 11


def test_load_is_idempotent(
    db: Connection, tiny_topics: list[Topic], tiny_sections: list[Section]
) -> None:
    first_counts = load_records(db, tiny_topics, tiny_sections)
    first = snapshot(db)
    second_counts = load_records(db, tiny_topics, tiny_sections)
    assert second_counts == first_counts
    assert snapshot(db) == first


def test_reload_replaces_changed_data(
    db: Connection, tiny_topics: list[Topic], tiny_sections: list[Section]
) -> None:
    load_records(db, tiny_topics, tiny_sections)
    counts = load_records(
        db, tiny_topics[:-1], [s for s in tiny_sections if s.standard_name == "CWE"]
    )
    assert counts == {"topics": 4, "standard_sections": 3, "section_topic_links": 3}


def test_unknown_cre_link_fails_loudly_and_changes_nothing(
    db: Connection, tiny_topics: list[Topic], tiny_sections: list[Section]
) -> None:
    load_records(db, tiny_topics, tiny_sections)
    before = snapshot(db)
    bad = replace(
        tiny_sections[0],
        links=[Link("999-999", "Linked To"), Link("999-998", "Automatically linked to")],
    )
    with pytest.raises(ValueError, match="2 section links point to 2 CRE id"):
        load_records(db, tiny_topics, [bad, *tiny_sections[1:]])
    assert snapshot(db) == before


def test_database_failure_rolls_back_whole_load(
    db: Connection, tiny_topics: list[Topic], tiny_sections: list[Section]
) -> None:
    load_records(db, tiny_topics, tiny_sections)
    before = snapshot(db)
    duplicate = [*tiny_sections, tiny_sections[0]]  # breaks the sections primary key
    with pytest.raises(Exception, match="duplicate key"):
        load_records(db, tiny_topics, duplicate)
    assert snapshot(db) == before


def test_removing_embedded_topic_is_refused(
    db: Connection, tiny_topics: list[Topic], tiny_sections: list[Section]
) -> None:
    load_records(db, tiny_topics, tiny_sections)
    embed_variant(db, FakeEmbedder(), "fake", "ASVS", batch_size=2)
    without_last = [t for t in tiny_topics if t.cre_id != "200-001"]
    sections = [s for s in tiny_sections if s.section_id != "311"]  # 311 links to 200-001
    with pytest.raises(ValueError, match="still have embeddings"):
        load_records(db, without_last, sections)


def test_fetch_round_trips_records(
    db: Connection, tiny_topics: list[Topic], tiny_sections: list[Section]
) -> None:
    load_records(db, tiny_topics, tiny_sections)
    topics = fetch_topics(db)
    assert [(t.cre_id, t.name, t.description, t.parent_cre_ids) for t in topics] == [
        (t.cre_id, t.name, t.description, t.parent_cre_ids) for t in tiny_topics
    ]
    fetched = fetch_sections(db)
    assert len(fetched) == len(tiny_sections)
    by_key = {(s.standard_name, s.section_id): s for s in tiny_sections}
    for section in fetched:
        original = by_key[(section.standard_name, section.section_id)]
        assert section.section_text == original.section_text
        assert section.hyperlink == original.hyperlink
        assert sorted(section.links, key=str) == sorted(original.links, key=str)
        assert section.expert_cre_ids() == original.expert_cre_ids()
