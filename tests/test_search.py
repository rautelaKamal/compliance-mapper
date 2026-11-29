"""DB search: exact cosine ranking, exactly min(k, n) results, loud on a missing variant."""

import numpy as np
import pytest

from compliance_mapper.db import Connection, vector_literal
from compliance_mapper.embed_topics import embed_variant, topic_texts
from compliance_mapper.embedding import FakeEmbedder
from compliance_mapper.records import Section, Topic
from compliance_mapper.search import SEARCH_SQL, make_db_search

pytestmark = pytest.mark.db

QUERIES = [
    "All admin logins need an OTP",
    "Verify that administrative logins require a one-time password as a second factor.",
    "Verify that regulated private data is stored encrypted while at rest.",
    "Verify that the application does not log credentials or encryption keys.",
    "nothing in common zzz",
]


@pytest.fixture
def embedded_db(loaded_db: Connection) -> Connection:
    """The tiny fixture loaded and embedded as variants exclude:ASVS and exclude:CWE."""
    embedder = FakeEmbedder()
    embed_variant(loaded_db, embedder, "fake", "ASVS", batch_size=2)
    embed_variant(loaded_db, embedder, "fake", "CWE", batch_size=2)
    return loaded_db


def brute_force_ranking(
    topics: list[Topic], sections: list[Section], query: str, exclude: str
) -> list[tuple[str, float]]:
    """Reference answer: numpy cosine over the same texts and embedder, sorted the same way."""
    embedder = FakeEmbedder()
    rows = topic_texts(topics, sections, exclude)
    matrix = embedder.embed([text for _, text in rows]).astype(np.float64)
    query_vector = embedder.embed([query])[0].astype(np.float64)
    scores = matrix @ query_vector  # rows are unit length, so dot product = cosine
    ranked = [(cre_id, float(score)) for (cre_id, _), score in zip(rows, scores, strict=True)]
    return sorted(ranked, key=lambda pair: (-pair[1], pair[0]))


@pytest.mark.parametrize("k", [0, 1, 3, 5, 10])
def test_returns_exactly_min_k_n_results(embedded_db: Connection, k: int) -> None:
    search = make_db_search(embedded_db, FakeEmbedder(), "fake")
    for query in QUERIES:
        assert len(search(query, k, "ASVS")) == min(k, 5)


def test_results_sorted_by_score_then_cre_id(embedded_db: Connection) -> None:
    search = make_db_search(embedded_db, FakeEmbedder(), "fake")
    for query in QUERIES:
        results = search(query, 10, "ASVS")
        assert results == sorted(results, key=lambda pair: (-pair[1], pair[0]))
    # A query sharing no words scores 0 everywhere: then the order is plain cre_id order.
    no_overlap = search("nothing in common zzz", 10, "ASVS")
    assert [score for _, score in no_overlap] == [0.0] * 5
    assert [cre_id for cre_id, _ in no_overlap] == sorted(cre_id for cre_id, _ in no_overlap)


@pytest.mark.parametrize("exclude", ["ASVS", "CWE"])
def test_db_ranking_equals_brute_force_numpy(
    embedded_db: Connection, tiny_topics: list[Topic], tiny_sections: list[Section], exclude: str
) -> None:
    search = make_db_search(embedded_db, FakeEmbedder(), "fake")
    for query in QUERIES:
        got = search(query, 10, exclude)
        expected = brute_force_ranking(tiny_topics, tiny_sections, query, exclude)
        assert [cre_id for cre_id, _ in got] == [cre_id for cre_id, _ in expected]
        assert np.allclose([s for _, s in got], [s for _, s in expected], atol=1e-5)


def test_finds_the_obvious_topic(embedded_db: Connection) -> None:
    search = make_db_search(embedded_db, FakeEmbedder(), "fake")
    assert search("encrypt data at rest", 1, "ASVS")[0][0] == "200-002"


def test_missing_variant_raises_and_never_falls_back(embedded_db: Connection) -> None:
    search = make_db_search(embedded_db, FakeEmbedder(), "fake")
    with pytest.raises(ValueError, match="exclude:NIST 800-53 v5"):
        search("admin login otp", 5, "NIST 800-53 v5")


def test_variant_of_another_model_is_not_used(embedded_db: Connection) -> None:
    search = make_db_search(embedded_db, FakeEmbedder(), "BAAI/bge-m3")
    with pytest.raises(ValueError, match="no embeddings"):
        search("admin login otp", 5, "ASVS")


def test_negative_k_raises(embedded_db: Connection) -> None:
    search = make_db_search(embedded_db, FakeEmbedder(), "fake")
    with pytest.raises(ValueError, match="k must be"):
        search("admin login otp", -1, "ASVS")


def test_query_plan_never_uses_the_approximate_index(embedded_db: Connection) -> None:
    """Even with sequential scans discouraged, Postgres cannot answer SEARCH_SQL with HNSW."""
    query_vector = vector_literal(FakeEmbedder().embed(["admin login otp"])[0])
    params = {"query": query_vector, "variant": "exclude:ASVS", "model": "fake", "k": 3}
    with embedded_db.transaction():
        embedded_db.execute("SET LOCAL enable_seqscan = off")
        plan_rows = embedded_db.execute("EXPLAIN " + SEARCH_SQL, params).fetchall()
    plan = "\n".join(row[0] for row in plan_rows)
    assert "topic_embeddings_hnsw" not in plan


def test_plan_check_would_detect_index_use(embedded_db: Connection) -> None:
    """Control for the test above: the usual ANN form of the query DOES pick the HNSW index,
    so 'not in plan' above really means 'cannot use it', not 'the check is blind'."""
    query_vector = vector_literal(FakeEmbedder().embed(["admin login otp"])[0])
    with embedded_db.transaction():
        embedded_db.execute("SET LOCAL enable_seqscan = off")
        plan_rows = embedded_db.execute(
            "EXPLAIN SELECT cre_id FROM topic_embeddings ORDER BY embedding <=> %s::vector LIMIT 3",
            (query_vector,),
        ).fetchall()
    assert "topic_embeddings_hnsw" in "\n".join(row[0] for row in plan_rows)
