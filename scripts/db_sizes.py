"""Print the database's size, per table and per embedding variant, as Markdown (read-only).

docs/DEPLOY.md section 3 uses these numbers to check that the live data fits a free
hosted Postgres. Every query is a SELECT, run in a read-only transaction, so the script
cannot change the database.

Usage: uv run python -m scripts.db_sizes            (the database at config.database_url())
"""

from psycopg import sql

from compliance_mapper.config import database_url
from compliance_mapper.db import Connection, connect

TABLE_SIZES = """
SELECT c.relname,
       pg_total_relation_size(c.oid),
       pg_relation_size(c.oid),
       pg_indexes_size(c.oid)
FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = 'public' AND c.relkind = 'r'
ORDER BY pg_total_relation_size(c.oid) DESC, c.relname
"""

INDEX_SIZES = """
SELECT i.relname, t.relname, pg_relation_size(i.oid)
FROM pg_index x
JOIN pg_class i ON i.oid = x.indexrelid
JOIN pg_class t ON t.oid = x.indrelid
JOIN pg_namespace n ON n.oid = t.relnamespace
WHERE n.nspname = 'public'
ORDER BY pg_relation_size(i.oid) DESC, i.relname
"""

VARIANT_SIZES = """
SELECT variant, count(*),
       sum(pg_column_size(embedding)),
       sum(pg_column_size(topic_text)),
       sum(pg_column_size(text_search))
FROM topic_embeddings GROUP BY variant ORDER BY variant
"""

# How much text each standard's sections carry (docs/DEPLOY.md D8: what a public API serves).
SECTION_TEXT = """
SELECT standard_name, count(*), round(avg(length(section_text)))::int
FROM standard_sections GROUP BY standard_name
ORDER BY avg(length(section_text)) DESC, standard_name
"""


def kb(n_bytes: int) -> str:
    """A byte count as whole kibibytes with thousands separators, e.g. 9494528 -> "9,272 kB"."""
    return f"{round(n_bytes / 1024):,} kB"


def table_rows(conn: Connection, table: str) -> int:
    """Exact row count of one table (the name comes from the catalog, quoted as an identifier)."""
    query = sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table))
    row = conn.execute(query).fetchone()
    return int(row[0]) if row is not None else 0


def one_value(conn: Connection, query: str) -> str:
    """The single value a one-row, one-column query returns, as text."""
    row = conn.execute(query).fetchone()
    return "" if row is None else str(row[0])


def report_lines(conn: Connection) -> list[str]:
    """Every section of the report, as Markdown lines."""
    lines = [
        f"- server: {one_value(conn, 'SHOW server_version')}",
        "- extension vector: "
        + one_value(conn, "SELECT extversion FROM pg_extension WHERE extname = 'vector'"),
        f"- whole database: {int(one_value(conn, 'SELECT pg_database_size(current_database())')):,}"
        " bytes",
        "",
        "| table | total | heap | indexes | rows |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, total, heap, indexes in conn.execute(TABLE_SIZES).fetchall():
        rows = table_rows(conn, name)
        lines.append(f"| `{name}` | {kb(total)} | {kb(heap)} | {kb(indexes)} | {rows:,} |")
    lines += ["", "| index | table | size |", "|---|---|---:|"]
    for index, table, size in conn.execute(INDEX_SIZES).fetchall():
        lines.append(f"| `{index}` | `{table}` | {kb(size)} |")
    lines += [
        "",
        "| variant | rows | vectors | topic text | tsvector |",
        "|---|---:|---:|---:|---:|",
    ]
    for variant, count, vectors, text, tsv in conn.execute(VARIANT_SIZES).fetchall():
        lines.append(f"| `{variant}` | {count:,} | {kb(vectors)} | {kb(text)} | {kb(tsv)} |")
    lines += ["", "| link type | links |", "|---|---:|"]
    link_counts = "SELECT link_type, count(*) FROM section_topic_links GROUP BY 1 ORDER BY 1"
    for link_type, count in conn.execute(link_counts).fetchall():
        lines.append(f"| {link_type} | {count:,} |")
    lines += ["", "| standard | sections | average section text (chars) |", "|---|---:|---:|"]
    for standard, count, avg_len in conn.execute(SECTION_TEXT).fetchall():
        lines.append(f"| {standard} | {count:,} | {avg_len} |")
    return lines


def main() -> None:
    """Connect, switch the session to read-only, print the report."""
    with connect() as conn:
        conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
        lines = report_lines(conn)
    target = database_url().rsplit("@", 1)[-1]  # never print the password
    print(f"Database sizes of {target} (made by scripts/db_sizes.py, read-only)\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
