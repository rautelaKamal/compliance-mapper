"""Baseline search: embed the query, rank stored topic vectors by cosine similarity in SQL.

Contract (docs/CONTRACTS.md section 4): search(query_text, k, exclude_standard) returns
up to k (cre_id, score) pairs, best first, read ONLY from variant 'exclude:<X>'.

Why an exact scan and not the HNSW index
----------------------------------------
pgvector's HNSW index is approximate, and when it is combined with a WHERE filter
(here: variant and model) it first takes its ~ef_search nearest candidates from the
WHOLE table and only then filters them. If most candidates belong to other variants,
fewer than k rows survive and the query silently returns too few results.
pgvector 0.8 can work around that with `hnsw.iterative_scan`, but that is still
approximate and still stops at `hnsw.max_scan_tuples`.

We do not need an index at all: one variant holds one row per OpenCRE topic (a few
hundred), and comparing a query with a few thousand 1024-dim vectors takes milliseconds.
So the query below sorts by the score expression `1 - (embedding <=> query)`. That is not
the `embedding <=> constant ASC` form an HNSW index can serve, so Postgres always reads
every row of the variant and sorts exactly. Benefits: the ranking is the true cosine
ranking (no index error mixed into our recall numbers), and the result has exactly
min(k, rows in variant) rows. A test checks that the plan never uses the HNSW index,
even when sequential scans are discouraged.
"""

from collections.abc import Callable

from compliance_mapper.db import Connection, vector_literal
from compliance_mapper.embedding import Embedder
from compliance_mapper.topic_text import variant_name

SearchFn = Callable[[str, int, str], list[tuple[str, float]]]

# Exact cosine ranking. <=> is pgvector's cosine DISTANCE (1 - cosine similarity), so
# 1 - distance is the similarity: higher is better. Ties are broken by cre_id.
SEARCH_SQL = """
SELECT cre_id, 1 - (embedding <=> %(query)s::vector) AS score
FROM topic_embeddings
WHERE variant = %(variant)s AND model = %(model)s
ORDER BY score DESC, cre_id ASC
LIMIT %(k)s
"""

COUNT_SQL = """
SELECT count(*) FROM topic_embeddings WHERE variant = %(variant)s AND model = %(model)s
"""


def count_variant_rows(conn: Connection, variant: str, model_name: str) -> int:
    """Return how many topic vectors are stored for this (variant, model)."""
    row = conn.execute(COUNT_SQL, {"variant": variant, "model": model_name}).fetchone()
    return int(row[0]) if row else 0


def rank_topics(
    conn: Connection, query_vector_literal: str, variant: str, model_name: str, k: int
) -> list[tuple[str, float]]:
    """Run the exact cosine query and return the top-k (cre_id, score) pairs, best first."""
    params = {"query": query_vector_literal, "variant": variant, "model": model_name, "k": k}
    rows = conn.execute(SEARCH_SQL, params).fetchall()
    return [(str(cre_id), float(score)) for cre_id, score in rows]


def make_db_search(conn: Connection, embedder: Embedder, model_name: str) -> SearchFn:
    """Return a search function that ranks topics stored in Postgres for one model.

    The returned function, for each call:
    1. picks the variant that excludes the held-out standard, and raises ValueError if
       it has no rows for this model (never falls back to another variant: that one
       would contain the held-out standard's text, i.e. leak the answers);
    2. embeds the query with the same embedder that built the stored vectors;
    3. runs the exact SQL ranking and checks it returned exactly min(k, rows) results.
    """

    def search(query_text: str, k: int, exclude_standard: str) -> list[tuple[str, float]]:
        """Return up to k (cre_id, cosine score) pairs, best first, from 'exclude:<X>'."""
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        variant = variant_name(exclude_standard)
        n_rows = count_variant_rows(conn, variant, model_name)
        if n_rows == 0:
            raise ValueError(
                f"no embeddings for variant {variant!r} and model {model_name!r}; "
                f"run: uv run python -m scripts.embed_topics --exclude {exclude_standard!r}"
            )
        query_vector = embedder.embed([query_text])[0]
        results = rank_topics(conn, vector_literal(query_vector), variant, model_name, k)
        if len(results) != min(k, n_rows):
            # Cannot happen with the exact scan; kept so a future change fails loudly.
            raise RuntimeError(f"expected {min(k, n_rows)} results, got {len(results)}")
        return results

    return search
