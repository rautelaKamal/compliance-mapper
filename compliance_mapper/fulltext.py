"""Keyword search with Postgres full-text search, over the same topic texts as the vectors.

Why: dense embeddings match meaning but can miss exact words ("backup", "sanitization",
"session"). Full-text search matches the words themselves. Week 2 fuses both (RRF).

How, in plain words:
1. Postgres turns the query into its stemmed keywords with the 'english' rules
   (to_tsvector: lower-case, stopwords removed, "authenticators" -> "authent").
2. We join those keywords with OR ('|'). An AND query would demand every word, and a
   long NIST statement would then match almost nothing.
3. Every topic text (stored as the tsvector column topic_embeddings.text_search, built
   from the same topic_text as the vectors) that contains at least one keyword is scored
   with ts_rank: more matching words, and rarer repeated ones, score higher. Rank
   normalization 1 divides by 1 + log(text length) so long topic texts do not win just
   by being long.

It reads only the 'exclude:<X>' variant, exactly like the dense search, so the held-out
standard's text can never be matched. Unlike dense search it may return fewer than k
topics: only topics sharing at least one keyword with the query are returned.
"""

from compliance_mapper.contracts import SearchFn
from compliance_mapper.db import Connection
from compliance_mapper.search import count_variant_rows
from compliance_mapper.topic_text import variant_name

DEFAULT_NORMALIZATION = 1

# The query's keywords (already stemmed by to_tsvector) are quoted, joined with ' | ' and
# cast straight to tsquery: the cast takes each quoted keyword exactly as it is, so
# nothing is stemmed twice and "user-level" stays one keyword. A query with only
# stopwords gives NULL, which matches nothing.
FULLTEXT_SQL = """
WITH q AS (
    SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery AS query
    FROM unnest(to_tsvector('english', %(query)s))
)
SELECT t.cre_id, ts_rank(t.text_search, q.query, %(normalization)s) AS score
FROM topic_embeddings AS t, q
WHERE t.variant = %(variant)s AND t.model = %(model)s AND t.text_search @@ q.query
ORDER BY score DESC, t.cre_id ASC
LIMIT %(k)s
"""


def rank_by_keywords(
    conn: Connection, query_text: str, variant: str, model_name: str, k: int, normalization: int
) -> list[tuple[str, float]]:
    """Run the full-text query and return up to k (cre_id, ts_rank score) pairs, best first."""
    params = {
        "query": query_text,
        "variant": variant,
        "model": model_name,
        "k": k,
        "normalization": normalization,
    }
    rows = conn.execute(FULLTEXT_SQL, params).fetchall()
    return [(str(cre_id), float(score)) for cre_id, score in rows]


def make_fulltext_search(
    conn: Connection, model_name: str, normalization: int = DEFAULT_NORMALIZATION
) -> SearchFn:
    """Return a keyword search function over the stored topic texts of one model's rows.

    model_name only selects which stored rows to read (each variant's topic texts are
    stored once per embedding model); no model is loaded. A missing variant raises
    ValueError, never a fallback, for the same leakage reason as the dense search.
    """

    def search(query_text: str, k: int, exclude_standard: str) -> list[tuple[str, float]]:
        """Return up to k (cre_id, keyword score) pairs, best first, from 'exclude:<X>'."""
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        variant = variant_name(exclude_standard)
        if count_variant_rows(conn, variant, model_name) == 0:
            raise ValueError(f"no rows for variant {variant!r} and model {model_name!r}")
        return rank_by_keywords(conn, query_text, variant, model_name, k, normalization)

    return search
