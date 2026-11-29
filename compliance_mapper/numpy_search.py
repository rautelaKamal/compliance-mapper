"""Brute-force, in-memory reference implementation of the contract search (CONTRACTS.md s.4).

No database and no approximate index: every topic is scored against the query. It is the
reference the SQL search is checked against, and it lets the eval run without Postgres.

Leakage rule: topic texts are built by compliance_mapper.topic_text.build_topic_text with
the same exclude_standard the caller passes, so the held-out standard's text is never
embedded into the index used to answer its own questions.
"""

from collections.abc import Sequence

import numpy as np

from compliance_mapper.contracts import SearchFn
from compliance_mapper.embedding import Embedder
from compliance_mapper.metrics import rank_results
from compliance_mapper.records import Section, Topic
from compliance_mapper.topic_text import build_topic_text, sections_by_topic, variant_name


def build_topic_texts(
    topics: Sequence[Topic], sections: Sequence[Section], exclude_standard: str
) -> list[str]:
    """Return one topic text per topic (same order as topics), excluding one standard.

    The text itself comes only from build_topic_text, the single place that knows the
    leakage rule.
    """
    grouped = sections_by_topic(sections)
    return [
        build_topic_text(topic, grouped.get(topic.cre_id, []), exclude_standard) for topic in topics
    ]


def make_numpy_search(
    topics: Sequence[Topic], sections: Sequence[Section], embedder: Embedder
) -> SearchFn:
    """Return a search function that ranks every topic by cosine similarity to the query.

    How it works:
    1. topics are put in cre_id order once, so row i of the matrix is always the same topic;
    2. the first time an exclude_standard is asked for, every topic's text is built without
       that standard and embedded once; the matrix is cached for later queries;
    3. a query is embedded, and its score against each topic is a dot product, which is
       the cosine similarity because the embedder returns unit-length vectors;
    4. results are ordered by score desc, then cre_id asc, and cut to exactly min(k, n).
    """
    ordered_topics = sorted(topics, key=lambda topic: topic.cre_id)
    if not ordered_topics:
        raise ValueError("make_numpy_search needs at least one topic")
    cre_ids = [topic.cre_id for topic in ordered_topics]
    section_list = list(sections)
    matrix_cache: dict[str, np.ndarray] = {}

    def topic_matrix(exclude_standard: str) -> np.ndarray:
        """Return the (n_topics, dim) embedding matrix for one exclude_standard, cached."""
        if exclude_standard not in matrix_cache:
            texts = build_topic_texts(ordered_topics, section_list, exclude_standard)
            matrix_cache[exclude_standard] = embedder.embed(texts)
        return matrix_cache[exclude_standard]

    def search(query_text: str, k: int, exclude_standard: str) -> list[tuple[str, float]]:
        """Return up to k (cre_id, score) pairs, best first, never using exclude_standard."""
        variant_name(exclude_standard)  # raises ValueError if exclude_standard is empty
        if k < 0:
            raise ValueError(f"k must not be negative, got {k}")
        matrix = topic_matrix(exclude_standard)
        query_vector = embedder.embed([query_text])[0]
        scores = matrix @ query_vector
        pairs = [(cre_id, float(score)) for cre_id, score in zip(cre_ids, scores, strict=True)]
        return rank_results(pairs)[:k]

    return search
