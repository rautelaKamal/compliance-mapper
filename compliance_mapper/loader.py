"""Move topic and section records between the JSONL files and Postgres.

- load_records(): JSONL records -> tables topics, standard_sections, section_topic_links.
- fetch_topics() / fetch_sections(): tables -> the same Topic / Section records, so code
  after loading (e.g. building topic text) reads the database, the source of truth.
"""

from collections import defaultdict

from compliance_mapper.db import Connection
from compliance_mapper.records import Link, Section, Topic

# One fixed query per loaded table (written out, so no SQL is built from strings).
COUNT_QUERIES = {
    "topics": "SELECT count(*) FROM topics",
    "standard_sections": "SELECT count(*) FROM standard_sections",
    "section_topic_links": "SELECT count(*) FROM section_topic_links",
}

DELETE_LINKS = "DELETE FROM section_topic_links"

DELETE_SECTIONS = "DELETE FROM standard_sections"

UPSERT_TOPIC = """
INSERT INTO topics (cre_id, name, description, parent_cre_ids)
VALUES (%s, %s, %s, %s)
ON CONFLICT (cre_id) DO UPDATE
SET name = EXCLUDED.name,
    description = EXCLUDED.description,
    parent_cre_ids = EXCLUDED.parent_cre_ids
"""

COUNT_STALE_TOPICS_WITH_EMBEDDINGS = """
SELECT count(DISTINCT cre_id) FROM topic_embeddings WHERE NOT (cre_id = ANY(%s))
"""

DELETE_STALE_TOPICS = "DELETE FROM topics WHERE NOT (cre_id = ANY(%s))"

INSERT_SECTION = """
INSERT INTO standard_sections (standard_name, section_id, section_text, hyperlink)
VALUES (%s, %s, %s, %s)
"""

INSERT_LINK = """
INSERT INTO section_topic_links (standard_name, section_id, cre_id, link_type)
VALUES (%s, %s, %s, %s)
"""

SELECT_TOPICS = """
SELECT cre_id, name, description, parent_cre_ids FROM topics ORDER BY cre_id
"""

SELECT_SECTIONS = """
SELECT standard_name, section_id, section_text, hyperlink
FROM standard_sections
ORDER BY standard_name, section_id
"""

SELECT_LINKS = """
SELECT standard_name, section_id, cre_id, link_type
FROM section_topic_links
ORDER BY standard_name, section_id, cre_id, link_type
"""

SELECT_STANDARD_NAMES = "SELECT DISTINCT standard_name FROM standard_sections ORDER BY 1"

LinkRow = tuple[str, str, str, str]


def link_rows(sections: list[Section]) -> list[LinkRow]:
    """Flatten sections into unique (standard, section_id, cre_id, link_type) rows, sorted.

    A set removes exact duplicates, which would otherwise break the table's primary key.
    """
    rows = {
        (s.standard_name, s.section_id, link.cre_id, link.link_type)
        for s in sections
        for link in s.links
    }
    return sorted(rows)


def unknown_link_rows(links: list[LinkRow], topics: list[Topic]) -> list[LinkRow]:
    """Return the link rows whose cre_id is not one of the given topics.

    These are checked up front so we can fail with a count instead of silently dropping
    them (dropping links would quietly shrink the answer key).
    """
    known = {t.cre_id for t in topics}
    return [row for row in links if row[2] not in known]


def load_records(conn: Connection, topics: list[Topic], sections: list[Section]) -> dict[str, int]:
    """Replace the database's topics, sections and links with these records; return row counts.

    Everything happens in ONE transaction, so a failure leaves the old data untouched.
    Re-running with the same input gives the same table contents (idempotent):
    - links and sections are deleted and re-inserted;
    - topics are upserted, not deleted first, because topic_embeddings points at them;
      topics no longer in the input are then deleted, unless they still have embeddings,
      in which case we stop and say so (those embeddings would be stale).
    """
    links = link_rows(sections)
    unknown = unknown_link_rows(links, topics)
    if unknown:
        missing = sorted({row[2] for row in unknown})
        raise ValueError(
            f"{len(unknown)} section links point to {len(missing)} CRE id(s) not in topics, "
            f"e.g. {missing[:5]}; refusing to load (fix the ingestion output)"
        )
    topic_ids = [t.cre_id for t in topics]
    with conn.transaction():
        conn.execute(DELETE_LINKS)
        conn.execute(DELETE_SECTIONS)
        with conn.cursor() as cur:
            cur.executemany(
                UPSERT_TOPIC,
                [(t.cre_id, t.name, t.description, list(t.parent_cre_ids)) for t in topics],
            )
        stale_row = conn.execute(COUNT_STALE_TOPICS_WITH_EMBEDDINGS, (topic_ids,)).fetchone()
        stale_with_embeddings = stale_row[0] if stale_row else 0
        if stale_with_embeddings:
            raise ValueError(
                f"{stale_with_embeddings} topic(s) to be removed still have embeddings; "
                "delete their topic_embeddings rows (or TRUNCATE topic_embeddings) and re-embed"
            )
        conn.execute(DELETE_STALE_TOPICS, (topic_ids,))
        with conn.cursor() as cur:
            cur.executemany(
                INSERT_SECTION,
                [(s.standard_name, s.section_id, s.section_text, s.hyperlink) for s in sections],
            )
            cur.executemany(INSERT_LINK, links)
    return table_counts(conn)


def table_counts(conn: Connection) -> dict[str, int]:
    """Return the number of rows in each loaded table, for printing after a load."""
    counts: dict[str, int] = {}
    for table, query in COUNT_QUERIES.items():
        row = conn.execute(query).fetchone()
        counts[table] = row[0] if row else 0
    return counts


def fetch_topics(conn: Connection) -> list[Topic]:
    """Read all topics from the database as Topic records, sorted by cre_id.

    The table has no related_cre_ids or tags columns (see docs/CONTRACTS.md section 2),
    so those come back empty; topic text does not use them.
    """
    rows = conn.execute(SELECT_TOPICS).fetchall()
    return [
        Topic(cre_id=r[0], name=r[1], description=r[2], parent_cre_ids=list(r[3])) for r in rows
    ]


def fetch_sections(conn: Connection) -> list[Section]:
    """Read all sections with their links from the database, sorted by (standard, section_id).

    opencre_doc_id is not stored in the table, so it comes back as "".
    """
    links_by_section: dict[tuple[str, str], list[Link]] = defaultdict(list)
    for standard_name, section_id, cre_id, link_type in conn.execute(SELECT_LINKS).fetchall():
        links_by_section[(standard_name, section_id)].append(Link(cre_id, link_type))
    return [
        Section(
            standard_name=r[0],
            section_id=r[1],
            section_text=r[2],
            hyperlink=r[3],
            opencre_doc_id="",
            links=links_by_section.get((r[0], r[1]), []),
        )
        for r in conn.execute(SELECT_SECTIONS).fetchall()
    ]


def fetch_standard_names(conn: Connection) -> list[str]:
    """Return the distinct standard names that have sections in the database, sorted."""
    return [row[0] for row in conn.execute(SELECT_STANDARD_NAMES).fetchall()]
