"""DB tests for full-text search and the RRF hybrid, on the tiny fixture."""

import pytest

from compliance_mapper.db import Connection
from compliance_mapper.embed_topics import embed_variant
from compliance_mapper.embedding import FakeEmbedder
from compliance_mapper.fulltext import make_fulltext_search
from compliance_mapper.hybrid import first_line, make_hybrid_search
from compliance_mapper.rrf import rrf_fuse
from compliance_mapper.search import make_db_search

pytestmark = pytest.mark.db


@pytest.fixture
def embedded(loaded_db: Connection) -> Connection:
    """The fixture DB with fake-embedded variants that exclude ASVS and NIST."""
    embed_variant(loaded_db, FakeEmbedder(), "fake", "ASVS", batch_size=2)
    embed_variant(loaded_db, FakeEmbedder(), "fake", "NIST 800-53 v5", batch_size=2)
    return loaded_db


def test_fulltext_finds_topics_sharing_a_stemmed_word(embedded: Connection) -> None:
    search = make_fulltext_search(embedded, "fake")
    # "encrypted" stems to "encrypt": topic 200-002's text has "Encrypt data at rest" and
    # (via CWE) "Missing Encryption of Sensitive Data".
    results = search("data must be encrypted", 5, "ASVS")
    assert results[0][0] == "200-002"
    assert all(score > 0 for _, score in results)


def test_fulltext_with_only_stopwords_returns_nothing(embedded: Connection) -> None:
    assert make_fulltext_search(embedded, "fake")("the and of", 5, "ASVS") == []


def test_fulltext_never_matches_held_out_text(embedded: Connection) -> None:
    # In the fixture, "identification" appears only in a NIST section title
    # ("IA-2 IDENTIFICATION AND AUTHENTICATION"). With NIST held out it must match
    # nothing; with ASVS held out (NIST text kept in the index) it does match.
    search = make_fulltext_search(embedded, "fake")
    assert search("identification", 5, "NIST 800-53 v5") == []
    assert [c for c, _ in search("identification", 5, "ASVS")] != []


def test_fulltext_missing_variant_raises(embedded: Connection) -> None:
    with pytest.raises(ValueError):
        make_fulltext_search(embedded, "fake")("anything", 5, "CWE")


def test_hybrid_equals_rrf_of_its_two_parts(embedded: Connection) -> None:
    embedder = FakeEmbedder()
    query = "administrative logins need a one-time password"
    hybrid = make_hybrid_search(embedded, embedder, "fake", rrf_k=60, depth=5)
    dense = [c for c, _ in make_db_search(embedded, embedder, "fake")(query, 5, "ASVS")]
    words = [c for c, _ in make_fulltext_search(embedded, "fake")(query, 5, "ASVS")]
    assert hybrid(query, 3, "ASVS") == rrf_fuse([dense, words], top_n=3, k=60)
    assert len(hybrid(query, 5, "ASVS")) == 5  # dense list is complete -> min(k, n)


def test_first_line_is_the_title_of_a_title_plus_statement_query() -> None:
    assert first_line("AC-1 POLICY AND PROCEDURES\na. Develop a policy.") == (
        "AC-1 POLICY AND PROCEDURES"
    )
    assert first_line("Missing Encryption of Sensitive Data") == (
        "Missing Encryption of Sensitive Data"
    )


def test_hybrid_title_only_keywords_equals_rrf_of_dense_full_and_keywords_title(
    embedded: Connection,
) -> None:
    embedder = FakeEmbedder()
    query = "Encrypt data\nadministrative logins need a one-time password"
    hybrid = make_hybrid_search(
        embedded, embedder, "fake", rrf_k=60, depth=5, keyword_query=first_line
    )
    dense = [c for c, _ in make_db_search(embedded, embedder, "fake")(query, 5, "ASVS")]
    words = [c for c, _ in make_fulltext_search(embedded, "fake")("Encrypt data", 5, "ASVS")]
    assert hybrid(query, 3, "ASVS") == rrf_fuse([dense, words], top_n=3, k=60)
