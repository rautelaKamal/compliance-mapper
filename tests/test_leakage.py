"""Tests for the leakage analysis: hand-worked overlap maths, the recommendation rule,
the embedding cache, and an end-to-end run on the tiny fixture with the fake embedder."""

import json
from pathlib import Path

import numpy as np
import pytest

import compliance_mapper.leakage as lk
from compliance_mapper.embedding import FakeEmbedder
from compliance_mapper.leakage import (
    VARIANT_EXCLUDED,
    VARIANT_NAME_ONLY,
    VARIANT_NO_EXCLUSION,
    ScoreRow,
    containment,
    content_words,
    cosine_summary,
    embed_with_cache,
    jaccard,
    linked_mask,
    rank_by_leakage,
    recommend,
    run_analysis,
    section_overlap,
    standard_cases,
    text_features,
    text_ngrams,
    tokenize,
    variant_topic_texts,
    word_ngrams,
)
from compliance_mapper.records import (
    read_jsonl,
    read_sections,
    read_topics,
    write_jsonl,
)
from compliance_mapper.topic_text import sections_by_topic
from scripts.leakage_report import main as report_main

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"


# --- tokenization and n-grams ----------------------------------------------------------


def test_tokenize_lowercases_and_drops_punctuation() -> None:
    assert tokenize("AU-2 EVENT LOGGING") == ["au", "2", "event", "logging"]
    assert tokenize("One-time password, please!") == ["one", "time", "password", "please"]


def test_word_ngrams_hand_worked() -> None:
    # 6 words -> 6 - 5 + 1 = 2 five-grams.
    assert word_ngrams(["a", "b", "c", "d", "e", "f"]) == {"a b c d e", "b c d e f"}
    # exactly 5 words -> 1 five-gram.
    assert word_ngrams(["a", "b", "c", "d", "e"]) == {"a b c d e"}


def test_short_text_has_no_five_grams() -> None:
    # "AU-2 EVENT LOGGING" is 4 words: 4 - 5 + 1 = 0 five-grams.
    assert text_ngrams("AU-2 EVENT LOGGING") == set()
    assert text_features("AU-2 EVENT LOGGING").ngrams == frozenset()
    # ...but it still has content words to measure ("2" is one character, so dropped).
    assert text_features("AU-2 EVENT LOGGING").words == {"au", "event", "logging"}


def test_text_ngrams_do_not_cross_line_breaks() -> None:
    # Line 1 has 3 words, line 2 has 3 words: no line has 5 words, so no 5-grams,
    # even though the joined text has 6 words.
    assert text_ngrams("a b c\nd e f") == set()


# --- Jaccard and containment -----------------------------------------------------------

SECTION = "the quick brown fox jumps over"  # 6 words -> 2 five-grams
TOPIC = "a quick brown fox jumps over the dog"  # 8 words -> 4 five-grams


def test_containment_and_jaccard_hand_worked() -> None:
    s = text_ngrams(SECTION)
    # s = {"the quick brown fox jumps", "quick brown fox jumps over"}
    t = text_ngrams(TOPIC)
    # t = {"a quick brown fox jumps", "quick brown fox jumps over",
    #      "brown fox jumps over the", "fox jumps over the dog"}
    assert s & t == {"quick brown fox jumps over"}
    # containment = |s ∩ t| / |s| = 1 / 2 = 0.5
    assert containment(s, t) == pytest.approx(0.5)
    # jaccard = |s ∩ t| / |s ∪ t| = 1 / (2 + 4 - 1) = 1 / 5 = 0.2
    assert jaccard(s, t) == pytest.approx(0.2)
    # containment the other way = 1 / 4 = 0.25 (it is not symmetric)
    assert containment(t, s) == pytest.approx(0.25)


def test_empty_sets_give_zero_not_an_error() -> None:
    assert jaccard(set(), set()) == 0.0
    assert containment(set(), {"x"}) == 0.0


def test_content_words_remove_stopwords_and_single_chars() -> None:
    words = content_words(tokenize("Verify that the application logs all events in a file"))
    # "that", "the", "all", "in", "a" are stopwords.
    assert words == {"verify", "application", "logs", "events", "file"}


def test_section_overlap_linked_vs_other_hand_worked() -> None:
    section = text_features(SECTION)
    topics = {
        "T1": text_features(TOPIC),  # linked: containment 0.5 (see above)
        "T2": text_features(SECTION),  # not linked: identical text, containment 1.0
        "T3": text_features("nothing in common here at all today"),  # containment 0.0
    }
    row = section_overlap(section, frozenset({"T1"}), topics)
    assert row.containment_linked == pytest.approx(0.5)
    # other = mean(1.0, 0.0) = 0.5
    assert row.containment_nonlinked == pytest.approx(0.5)
    # content words of the section: quick brown fox jumps (the, over are stopwords).
    # T1 has all 4 -> 1.0 ; T2 has all 4 -> 1.0 ; T3 has none -> 0.0 ; other = 0.5
    assert row.words_linked == pytest.approx(1.0)
    assert row.words_nonlinked == pytest.approx(0.5)


def test_section_overlap_short_section_has_no_five_gram_values() -> None:
    row = section_overlap(
        text_features("AU-2 EVENT LOGGING"),
        frozenset({"T1"}),
        {"T1": text_features("Event logging"), "T2": text_features("Encryption")},
    )
    assert row.containment_linked is None
    assert row.jaccard_linked is None
    # content words {au, event, logging}; T1 has {event, logging} -> 2/3 ; T2 -> 0
    assert row.words_linked == pytest.approx(2 / 3)
    assert row.words_nonlinked == pytest.approx(0.0)


# --- cosine ----------------------------------------------------------------------------


def test_cosine_summary_hand_worked() -> None:
    sections = np.array([[1.0, 0.0], [0.0, 1.0]])
    topics = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    mask = linked_mask([frozenset({"A"}), frozenset({"B"})], ["A", "B", "C"])
    # cosines: section 0 -> [1.0, 0.0, 0.6] ; section 1 -> [0.0, 1.0, 0.8]
    # linked:   s0 = 1.0, s1 = 1.0                -> mean 1.0
    # other:    s0 = (0.0 + 0.6)/2 = 0.3, s1 = (0.0 + 0.8)/2 = 0.4 -> mean 0.35
    result = cosine_summary(sections, topics, mask)
    assert result.linked == pytest.approx(1.0)
    assert result.nonlinked == pytest.approx(0.35)
    assert result.gap == pytest.approx(0.65)


class CountingEmbedder(FakeEmbedder):
    """FakeEmbedder that remembers how many texts it was asked to embed."""

    def __init__(self) -> None:
        super().__init__(dim=16)
        self.calls: list[int] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls.append(len(texts))
        return super().embed(texts)


def test_embed_cache_reuses_vectors_and_batches(tmp_path: Path) -> None:
    emb = CountingEmbedder()
    texts = ["alpha one", "beta two", "gamma three", "alpha one"]
    first = embed_with_cache(texts, emb, "m", tmp_path, batch_size=2)
    # 3 distinct texts, batch size 2 -> batches of 2 and 1.
    assert emb.calls == [2, 1]
    assert first.n_embedded == 3 and first.n_cached == 0
    assert first.vectors.shape == (4, 16)
    assert np.allclose(first.vectors[0], first.vectors[3])
    second = embed_with_cache(texts, emb, "m", tmp_path, batch_size=2)
    assert emb.calls == [2, 1]  # nothing new embedded
    assert second.n_embedded == 0 and second.n_cached == 3
    assert np.allclose(first.vectors, second.vectors)
    # A different model name never reuses the cache.
    embed_with_cache(texts, emb, "other-model", tmp_path, batch_size=2)
    assert emb.calls == [2, 1, 2, 1]


# --- recommendation rule ---------------------------------------------------------------


def test_recommend_picks_lowest_leakage_with_enough_cases() -> None:
    rows = [
        ScoreRow("ASVS", 250, 0.30),  # leaks (>= 0.05) -> easy case, not main
        ScoreRow("NIST 800-53 v5", 200, 0.02),
        ScoreRow("CWE", 400, 0.01),  # lowest score with enough cases -> main
        ScoreRow("Tiny", 40, 0.00),  # too few cases to be main
    ]
    rec = recommend(rows, min_cases=100, leak_threshold=0.05)
    assert rec.main_standard == "CWE"
    assert rec.main_score == pytest.approx(0.01)
    assert rec.easy_case_leaks is True
    assert rec.easy_case_standard == "ASVS"
    assert rec.eligible == ["CWE", "NIST 800-53 v5"]


def test_recommend_asvs_can_be_main_when_it_does_not_leak() -> None:
    rows = [ScoreRow("ASVS", 250, 0.01), ScoreRow("CWE", 400, 0.03)]
    rec = recommend(rows, min_cases=100, leak_threshold=0.05)
    assert rec.main_standard == "ASVS"
    assert rec.easy_case_leaks is False
    assert rec.easy_case_standard is None


def test_recommend_tie_prefers_more_cases_then_name() -> None:
    rows = [ScoreRow("B", 150, 0.0), ScoreRow("A", 150, 0.0), ScoreRow("C", 300, 0.0)]
    assert recommend(rows, min_cases=100).main_standard == "C"
    assert recommend(rows[:2], min_cases=100).main_standard == "A"


def test_recommend_threshold_is_inclusive() -> None:
    # A score exactly at the threshold counts as leaking.
    rec = recommend([ScoreRow("ASVS", 300, 0.05)], min_cases=100, leak_threshold=0.05)
    assert rec.easy_case_leaks is True
    assert rec.main_standard is None
    assert any("No standard" in n for n in rec.notes)


def test_recommend_warns_when_every_candidate_leaks_and_handles_missing_asvs() -> None:
    rec = recommend([ScoreRow("CWE", 300, 0.2), ScoreRow("X", 50, None)], min_cases=100)
    assert rec.main_standard == "CWE"
    assert rec.easy_case_leaks is None
    assert any("Warning" in n for n in rec.notes)
    assert any("not analysed" in n for n in rec.notes)


def test_rank_by_leakage_most_first_unscored_last() -> None:
    rows = [ScoreRow("A", 10, 0.1), ScoreRow("B", 10, None), ScoreRow("C", 10, 0.3)]
    assert [r.standard for r in rank_by_leakage(rows)] == ["C", "A", "B"]


# --- whole pipeline on the tiny fixture ------------------------------------------------


def test_excluded_variant_never_contains_held_out_text() -> None:
    topics = read_topics(FIXTURE / "topics.jsonl")
    sections = read_sections(FIXTURE / "sections.jsonl")
    grouped = sections_by_topic(sections)
    for standard in sorted({s.standard_name for s in sections}):
        texts = variant_topic_texts(topics, grouped, standard)
        held_out = [s.section_text for s in sections if s.standard_name == standard]
        for topic_text in texts[VARIANT_EXCLUDED].values():
            for line in topic_text.split("\n"):
                assert line not in held_out
        # name-only is exactly the topic name.
        assert texts[VARIANT_NAME_ONLY] == {t.cre_id: t.name for t in topics}


def test_run_analysis_on_tiny_fixture(tmp_path: Path) -> None:
    topics = read_topics(FIXTURE / "topics.jsonl")
    sections = read_sections(FIXTURE / "sections.jsonl")
    result = run_analysis(topics, sections, FakeEmbedder(), "fake", tmp_path, 4, min_sections=2)
    by_name = {r.standard: r for r in result.standards}
    # ASVS and NIST have 3 cases each; CWE has only 1 expert-linked section.
    assert sorted(by_name) == ["ASVS", "NIST 800-53 v5"]
    asvs, nist = by_name["ASVS"], by_name["NIST 800-53 v5"]
    assert asvs.n_cases == 3 and asvs.n_short_cases == 0
    # "AU-2 EVENT LOGGING" has 4 words -> the one short NIST case.
    assert nist.n_cases == 3 and nist.n_short_cases == 1 and nist.n_measured_cases == 2
    # No other standard copies ASVS wording, so nothing leaks in the excluded variant...
    assert asvs.overlap[VARIANT_EXCLUDED].containment_linked == pytest.approx(0.0)
    assert asvs.leakage_score == pytest.approx(0.0)
    assert asvs.n_exact_copies == 0
    # ...but without exclusion every ASVS section sits in its own linked topics' text.
    assert asvs.overlap[VARIANT_NO_EXCLUSION].containment_linked == pytest.approx(1.0)
    assert asvs.cosine[VARIANT_NO_EXCLUSION].gap > asvs.cosine[VARIANT_EXCLUDED].gap
    assert result.n_texts_embedded > 0


def test_analysis_detects_another_standard_copying_asvs(tmp_path: Path) -> None:
    """A 'Copycat' standard repeats an ASVS sentence word for word; the excluded variant
    must still show it, because the copy comes from a standard that is NOT held out."""
    rows = read_jsonl(FIXTURE / "sections.jsonl")
    asvs_v221 = next(r for r in rows if r["section_id"] == "V2.2.1")
    copy = dict(asvs_v221, standard_name="Copycat", section_id="C1", opencre_doc_id="C:1")
    write_jsonl(tmp_path / "sections.jsonl", [*rows, copy])
    sections = read_sections(tmp_path / "sections.jsonl")
    topics = read_topics(FIXTURE / "topics.jsonl")
    result = run_analysis(
        topics, sections, FakeEmbedder(), "fake", tmp_path / "cache", 4, min_sections=3
    )
    asvs = next(r for r in result.standards if r.standard == "ASVS")
    assert asvs.n_exact_copies == 1
    # 1 of 3 ASVS cases is fully contained in its one linked topic -> linked mean = 1/3.
    assert asvs.overlap[VARIANT_EXCLUDED].containment_linked == pytest.approx(1 / 3)
    assert asvs.leakage_score is not None and asvs.leakage_score > 0.3
    assert asvs.top_cases[0] == ("ASVS:V2.2.1", 1.0)
    # Copycat itself has only 1 case, so with min_sections=3 it is not analysed.
    assert [c.case_id for c in standard_cases(sections, "Copycat", {"100-002"})] == ["Copycat:C1"]
    assert "Copycat" not in {r.standard for r in result.standards}


def test_report_script_end_to_end(tmp_path: Path) -> None:
    out = tmp_path / "leakage-report.md"
    out_json = tmp_path / "leakage.json"
    argv = [
        "--embedder",
        "fake",
        "--min-sections",
        "2",
        "--min-main-cases",
        "2",
        "--data-dir",
        str(FIXTURE),
        "--output",
        str(out),
        "--json-output",
        str(out_json),
        "--cache-dir",
        str(tmp_path / "cache"),
    ]
    assert report_main(argv) == 0
    report = out.read_text()
    assert report.startswith("# Leakage report")
    assert "uv run python -m scripts.leakage_report --embedder fake" in report
    assert "| ASVS | 3 | 0 | 3 |" in report
    assert "## Ranking: most to least leakage" in report
    # Both have score 0; ASVS has more measured cases (3 vs 2), so it wins the tie.
    assert "**Main test standard: ASVS**" in report
    data = json.loads(out_json.read_text())
    assert data["recommendation"]["main_standard"] == "ASVS"
    assert [r["standard"] for r in data["ranking"]] == ["ASVS", "NIST 800-53 v5"]
    first_embedded = data["analysis"]["n_texts_embedded"]
    assert first_embedded > 0
    # Second run reads every vector from the cache.
    assert report_main(argv) == 0
    assert json.loads(out_json.read_text())["analysis"]["n_texts_embedded"] == 0


def _result_with_name_gap(standard: str, words_gap: float | None) -> lk.StandardResult:
    """Build a StandardResult whose only meaningful number is the name-only words gap."""
    empty = lk.OverlapSummary(None, None, None, None, None, None, None, None)
    name_only = lk.OverlapSummary(None, None, None, None, None, None, None, words_gap)
    return lk.StandardResult(
        standard=standard,
        n_cases=0,
        n_short_cases=0,
        n_measured_cases=0,
        n_topics_changed_by_exclusion=0,
        n_exact_copies=0,
        leakage_score=None,
        overlap={lk.VARIANT_EXCLUDED: empty, lk.VARIANT_NAME_ONLY: name_only},
        cosine={},
    )


def test_name_echo_reads_name_only_content_word_gap_and_ranks() -> None:
    # A: 0.25 of a section's content words are in its right topic's NAME beyond chance;
    # B: 0.10; C: not measurable -> ranked last.
    a = _result_with_name_gap("A", 0.25)
    b = _result_with_name_gap("B", 0.10)
    c = _result_with_name_gap("C", None)
    assert lk.name_echo(a) == 0.25
    assert lk.rank_by_name_echo([b, c, a]) == [("A", 0.25), ("B", 0.10), ("C", None)]
