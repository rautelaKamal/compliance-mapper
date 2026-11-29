"""Tests for the brute-force reference search on the tiny fixture, with the fake embedder."""

from pathlib import Path

import numpy as np
import pytest

from compliance_mapper.embedding import FakeEmbedder
from compliance_mapper.numpy_search import build_topic_texts, make_numpy_search
from compliance_mapper.records import Section, Topic, read_sections, read_topics

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"
ASVS_V611_TEXT = "Verify that regulated private data is stored encrypted while at rest."


def fixture_topics() -> list[Topic]:
    """Load the tiny fixture's 5 topics."""
    return read_topics(FIXTURE / "topics.jsonl")


def fixture_sections() -> list[Section]:
    """Load the tiny fixture's 9 sections."""
    return read_sections(FIXTURE / "sections.jsonl")


class CountingEmbedder:
    """A FakeEmbedder that records how many texts each embed() call received."""

    def __init__(self) -> None:
        self.inner = FakeEmbedder()
        self.dim = self.inner.dim
        self.calls: list[int] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        """Record the batch size, then embed with the fake embedder."""
        self.calls.append(len(texts))
        return self.inner.embed(texts)


def test_returns_exactly_min_k_n_results() -> None:
    search = make_numpy_search(fixture_topics(), fixture_sections(), FakeEmbedder())
    assert len(search("encryption", 3, "ASVS")) == 3
    assert len(search("encryption", 10, "ASVS")) == 5  # only 5 topics exist
    assert search("encryption", 0, "ASVS") == []


def test_results_are_sorted_score_desc_then_cre_id() -> None:
    search = make_numpy_search(fixture_topics(), fixture_sections(), FakeEmbedder())
    results = search("authentication logging encryption", 5, "ASVS")
    assert sorted(results, key=lambda pair: (-pair[1], pair[0])) == results
    assert sorted(cre_id for cre_id, _ in results) == [t.cre_id for t in fixture_topics()]


def test_finds_the_topic_sharing_words_with_the_query() -> None:
    search = make_numpy_search(fixture_topics(), fixture_sections(), FakeEmbedder())
    assert search("multi-factor authentication", 1, "ASVS")[0][0] == "100-002"
    assert search("event logging and monitoring", 1, "ASVS")[0][0] == "300-001"


def test_score_is_cosine_of_topic_text_and_query() -> None:
    topics = fixture_topics()
    sections = fixture_sections()
    embedder = FakeEmbedder()
    search = make_numpy_search(topics, sections, embedder)
    texts = build_topic_texts(topics, sections, "ASVS")
    vectors = embedder.embed([*texts, ASVS_V611_TEXT])
    expected = {t.cre_id: float(vectors[i] @ vectors[-1]) for i, t in enumerate(topics)}
    for cre_id, score in search(ASVS_V611_TEXT, 5, "ASVS"):
        assert score == pytest.approx(expected[cre_id], abs=1e-6)


def test_held_out_text_never_influences_ranking() -> None:
    # The query is an ASVS section's exact text. With exclude_standard=ASVS, the results
    # must be identical to a search built from data where ASVS sections never existed.
    topics = fixture_topics()
    all_sections = fixture_sections()
    without_asvs = [s for s in all_sections if s.standard_name != "ASVS"]
    with_asvs_data = make_numpy_search(topics, all_sections, FakeEmbedder())
    no_asvs_data = make_numpy_search(topics, without_asvs, FakeEmbedder())
    assert with_asvs_data(ASVS_V611_TEXT, 5, "ASVS") == no_asvs_data(ASVS_V611_TEXT, 5, "ASVS")


def test_including_the_held_out_text_would_change_the_score() -> None:
    # Sanity check that the test above is sensitive: if ASVS text is NOT excluded (we
    # exclude CWE instead), 200-002's text contains the query verbatim and scores higher.
    search = make_numpy_search(fixture_topics(), fixture_sections(), FakeEmbedder())
    clean = dict(search(ASVS_V611_TEXT, 5, "ASVS"))
    leaky = dict(search(ASVS_V611_TEXT, 5, "CWE"))
    assert leaky["200-002"] > clean["200-002"]


def test_topic_texts_are_embedded_once_per_exclude_standard() -> None:
    embedder = CountingEmbedder()
    search = make_numpy_search(fixture_topics(), fixture_sections(), embedder)
    search("first query", 5, "ASVS")  # embeds 5 topic texts, then 1 query
    search("second query", 5, "ASVS")  # cached topics: only 1 query
    search("third query", 5, "CWE")  # new variant: 5 topic texts, then 1 query
    assert embedder.calls == [5, 1, 1, 5, 1]


def test_score_ties_are_broken_by_cre_id() -> None:
    # Two topics with identical text get identical scores -> cre_id ascending.
    topics = [Topic(cre_id="900-002", name="logging"), Topic(cre_id="900-001", name="logging")]
    search = make_numpy_search(topics, [], FakeEmbedder())
    results = search("logging", 2, "ASVS")
    assert [cre_id for cre_id, _ in results] == ["900-001", "900-002"]
    assert results[0][1] == results[1][1]


def test_empty_exclude_standard_is_rejected() -> None:
    search = make_numpy_search(fixture_topics(), fixture_sections(), FakeEmbedder())
    with pytest.raises(ValueError):
        search("anything", 5, "")


def test_negative_k_is_rejected() -> None:
    search = make_numpy_search(fixture_topics(), fixture_sections(), FakeEmbedder())
    with pytest.raises(ValueError):
        search("anything", -1, "ASVS")


def test_no_topics_is_rejected() -> None:
    with pytest.raises(ValueError):
        make_numpy_search([], fixture_sections(), FakeEmbedder())
