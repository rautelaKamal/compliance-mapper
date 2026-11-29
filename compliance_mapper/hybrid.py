"""Hybrid search: dense (meaning) + full-text (words), fused with RRF.

For each query:
1. take the top `depth` topics from the dense search and from the full-text search,
   both reading only the 'exclude:<X>' variant;
2. fuse the two ranked lists with Reciprocal Rank Fusion (compliance_mapper.rrf);
3. return the top k fused topics, with the RRF score as the score.

`depth` is how far down each list RRF looks. It is at least k, so the result has
min(k, topics) entries whenever the dense list is complete.
"""

from collections.abc import Callable

from compliance_mapper.contracts import SearchFn
from compliance_mapper.db import Connection
from compliance_mapper.embedding import Embedder
from compliance_mapper.fulltext import DEFAULT_NORMALIZATION, make_fulltext_search
from compliance_mapper.rrf import DEFAULT_RRF_K, rrf_fuse
from compliance_mapper.search import make_db_search

DEFAULT_DEPTH = 50
KeywordQueryFn = Callable[[str], str]


def same_text(query_text: str) -> str:
    """Full-text side uses the whole query (step 1)."""
    return query_text


def first_line(query_text: str) -> str:
    """Full-text side uses only the first line of the query (step 1b).

    For NIST the official query is 'title' + newline + 'statement', so this is the title.
    ISO 27001 and CWE queries are one line, so for them it is the whole query.
    """
    return query_text.split("\n", 1)[0]


def ids_only(results: list[tuple[str, float]]) -> list[str]:
    """Drop the scores: RRF only uses the order."""
    return [cre_id for cre_id, _score in results]


def make_hybrid_search(
    conn: Connection,
    embedder: Embedder,
    model_name: str,
    rrf_k: int = DEFAULT_RRF_K,
    depth: int = DEFAULT_DEPTH,
    normalization: int = DEFAULT_NORMALIZATION,
    keyword_query: KeywordQueryFn = same_text,
) -> SearchFn:
    """Return a search function that fuses dense and full-text rankings with RRF.

    keyword_query picks which part of the query the full-text side sees (the dense side
    always sees the whole query).
    """
    dense = make_db_search(conn, embedder, model_name)
    keywords = make_fulltext_search(conn, model_name, normalization)

    def search(query_text: str, k: int, exclude_standard: str) -> list[tuple[str, float]]:
        """Return up to k (cre_id, RRF score) pairs, best first."""
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        n = max(depth, k)
        dense_ids = ids_only(dense(query_text, n, exclude_standard))
        keyword_ids = ids_only(keywords(keyword_query(query_text), n, exclude_standard))
        return rrf_fuse([dense_ids, keyword_ids], top_n=k, k=rrf_k)

    return search
