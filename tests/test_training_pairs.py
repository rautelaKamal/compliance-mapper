"""Unit tests for compliance_mapper/training_pairs.py and scripts/build_training_pairs.py.

All data here is made up; nothing needs data/processed, a model, a database or a network.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from compliance_mapper.records import EXPERT_LINK, Link, Section, Topic, write_jsonl
from compliance_mapper.topic_text import DEFAULT_MAX_CHARS, build_topic_text
from compliance_mapper.training_pairs import (
    AUTO_LINK,
    EXCLUDED_STANDARDS,
    automatic_link_counts,
    case_id_check,
    case_ids_in,
    case_section_texts,
    corpus_for,
    cwe_check,
    eval_titles,
    filter_sections,
    find_leaks,
    is_id_only,
    is_long_title,
    is_pair_source,
    jsonl_text,
    leak_checks,
    nist_control_id,
    nist_title,
    pair_counts,
    pair_rows,
    select_validation_standards,
    split_id_only,
    title_check,
    title_occurrences,
    token_pattern,
    topic_rows,
    training_standards,
    training_topic_text,
    validation_walk_order,
)
from scripts.build_training_pairs import build

NIST_CASE = "NIST 800-53 v5:AC-2 MADE-UP ACCOUNT CONTROL TITLE"
WSTG = "OWASP Web Security Testing Guide (WSTG)"
CWE_CASE = "CWE:79"
ISO_CASE = "ISO 27001:5.1"


def section(
    standard: str, section_id: str, text: str, expert: list[str], auto: list[str] | None = None
) -> Section:
    """A made-up section with expert links to `expert` and automatic links to `auto`."""
    links = [Link(cre_id=c, link_type=EXPERT_LINK) for c in expert]
    links += [Link(cre_id=c, link_type=AUTO_LINK) for c in auto or []]
    return Section(standard, section_id, text, None, "", links)


def topic_row(cre_id: str, name: str, sections: list[tuple[str, str, str]]) -> dict[str, Any]:
    """A made-up step6/data/topics.jsonl row; sections are (standard, section_id, text)."""
    return {
        "cre_id": cre_id,
        "name": name,
        "parent_cre_ids": [],
        "sections": [{"standard": s, "section_id": i, "text": t} for s, i, t in sections],
    }


# --- Standards and pair sources ----------------------------------------------------------


def test_the_five_excluded_standards() -> None:
    five = {"NIST 800-53 v5", "ISO 27001", "CWE", "Cloud Controls Matrix", "ETSI"}
    assert five == EXCLUDED_STANDARDS


def test_a_pair_source_needs_text_and_an_expert_link() -> None:
    assert is_pair_source(section("ASVS", "V1", "Verify a made-up thing.", ["111-111"]))
    assert not is_pair_source(section("ASVS", "V2", "   ", ["111-111"]))
    assert not is_pair_source(section("ASVS", "V3", "Verify.", [], auto=["111-111"]))


def test_training_standards_leave_out_excluded_and_link_less_standards() -> None:
    sections = [
        section("ASVS", "V1", "Verify a made-up thing.", ["111-111"]),
        section("SAMM", "S1", "A made-up practice.", ["222-222"]),
        section("NIST 800-53 v5", "AC-1 X", "AC-1 X", ["111-111"]),
        section("ETSI", "1.1", "Made-up clause.", ["111-111"]),
        section("BIML", "B1", "Only an automatic link.", [], auto=["111-111"]),
    ]
    assert training_standards(sections) == ["ASVS", "SAMM"]


def test_a_standard_off_the_full_text_allow_list_raises() -> None:
    sections = [section("PCI DSS", "1.1", "A made-up requirement.", ["111-111"])]
    with pytest.raises(ValueError, match="FULL_TEXT_STANDARDS"):
        training_standards(sections)


def test_automatic_links_are_counted_per_standard_and_never_expert() -> None:
    sections = [
        section("ASVS", "V1", "Made-up.", ["111-111"], auto=["222-222", "333-333"]),
        section("SAMM", "S1", "Made-up.", ["111-111"]),
        section("CWE", "1", "Made-up.", [], auto=["111-111"]),
    ]
    assert automatic_link_counts(sections, ["ASVS", "SAMM"]) == {"ASVS": 2, "SAMM": 0}


# --- Eval case ids and titles ------------------------------------------------------------


def test_nist_control_id_and_title() -> None:
    assert nist_control_id("AC-2 MADE-UP TITLE") == "AC-2"
    assert nist_title("AC-2 MADE-UP TITLE") == "MADE-UP TITLE"
    assert nist_control_id("SC-23(1)") == "SC-23(1)"
    assert nist_title("SC-23(1)") == ""


def test_case_section_texts_needs_every_non_nist_case() -> None:
    sections = [section("CWE", "79", "Made-up weakness title", [])]
    assert case_section_texts([NIST_CASE, CWE_CASE], sections) == {
        CWE_CASE: "Made-up weakness title"
    }
    with pytest.raises(ValueError, match="no section"):
        case_section_texts([CWE_CASE, ISO_CASE], sections)


def test_eval_titles_from_nist_ids_and_section_texts() -> None:
    texts = {CWE_CASE: " Made-up weakness title ", ISO_CASE: ""}
    titles = eval_titles([NIST_CASE, CWE_CASE, ISO_CASE, "NIST 800-53 v5:SC-23(1)"], texts)
    assert titles == {
        NIST_CASE: "MADE-UP ACCOUNT CONTROL TITLE",
        CWE_CASE: "Made-up weakness title",
    }


def test_long_titles_have_four_words_or_more() -> None:
    assert is_long_title("one two three four")
    assert not is_long_title("Made-up Account Management")


# --- Leak checks -------------------------------------------------------------------------


def test_case_id_check_is_a_case_sensitive_substring() -> None:
    check = case_id_check(CWE_CASE)
    assert check.rule == "b"
    assert check.pattern.search("see CWE:79 here")
    assert check.pattern.search("CWE:790")  # a plain substring, as the rule says
    assert not check.pattern.search("cwe:79")


def test_nist_token_is_a_whole_token_in_any_case() -> None:
    pattern = token_pattern("AC-2")
    for text in ("see AC-2.", "AC-2(1) applies", "(ac-2)", "AC-2"):
        assert pattern.search(text), text
    for text in ("AC-20", "MAC-2", "AC-21(1)", "AC 2"):
        assert not pattern.search(text), text
    assert token_pattern("SC-23(1)").search("as in SC-23(1).")
    assert not token_pattern("SC-23(1)").search("SC-23(10)")


def test_cwe_check_finds_the_usual_spellings_as_a_whole_token() -> None:
    check = cwe_check(CWE_CASE)
    assert check.rule == "d"
    for text in ("CWE-79", "see CWE 79.", "CWE:79", "cwe79", "(CWE-79)"):
        assert check.pattern.search(text), text
    for text in ("CWE-790", "CWE-179", "XCWE-79", "79"):
        assert not check.pattern.search(text), text


def test_cwe_check_refuses_an_id_that_is_not_a_number() -> None:
    with pytest.raises(ValueError, match="plain number"):
        cwe_check("CWE:79a")


def test_title_check_is_a_substring_in_any_case() -> None:
    check = title_check(CWE_CASE, "Made-up Weakness Of Logs")
    assert check.pattern.search("verify the made-up weakness of logs is avoided")
    assert not check.pattern.search("made-up weakness in logs")


def test_leak_checks_give_one_rule_per_kind_of_case() -> None:
    titles = {NIST_CASE: "MADE-UP ACCOUNT CONTROL TITLE", CWE_CASE: "Short title", ISO_CASE: "x"}
    checks = leak_checks([NIST_CASE, CWE_CASE, ISO_CASE], titles)
    by_rule = sorted((c.rule, c.case_id) for c in checks)
    assert by_rule == [
        ("b", CWE_CASE),
        ("b", ISO_CASE),
        ("b", NIST_CASE),
        ("c", NIST_CASE),  # the "<control id> <title>" string
        ("c", NIST_CASE),  # the control id token
        ("d", CWE_CASE),
        ("e", NIST_CASE),  # the only title with 4+ words
    ]


def test_find_leaks_reports_each_rule_and_case_once() -> None:
    checks = leak_checks([NIST_CASE], {NIST_CASE: "MADE-UP ACCOUNT CONTROL TITLE"})
    texts = ["AC-2 made-up account control title", "AC-2 again"]
    assert find_leaks(texts, checks) == [("c", NIST_CASE), ("e", NIST_CASE)]
    assert find_leaks(["nothing here"], checks) == []


def test_filter_sections_drops_on_the_id_or_the_text_and_keeps_the_rest() -> None:
    checks = leak_checks([NIST_CASE, CWE_CASE], {})
    clean = section("ASVS", "V1", "Verify a made-up thing.", ["111-111"])
    by_text = section("ASVS", "V2", "Avoid CWE-79 here.", ["111-111"])
    by_id = section("SAMM", "AC-2 copy", "A made-up practice.", ["111-111"])
    kept, drops = filter_sections([clean, by_text, by_id], checks)
    assert kept == [clean]
    assert [(d.standard, d.section_id, d.reasons) for d in drops] == [
        ("ASVS", "V2", [("d", CWE_CASE)]),
        ("SAMM", "AC-2 copy", [("c", NIST_CASE)]),
    ]


def test_case_ids_in_a_whole_file_text() -> None:
    assert case_ids_in('{"a": "CWE:79"}', [CWE_CASE, ISO_CASE]) == [CWE_CASE]
    assert case_ids_in('{"standard": "CWE", "id": "79"}', [CWE_CASE]) == []


def test_title_occurrences_count_texts_in_any_case() -> None:
    texts = ["Made-up Policy here", "made-up policy again", "nothing"]
    assert title_occurrences({ISO_CASE: "MADE-UP POLICY", "x:y": "absent"}, texts) == {
        ISO_CASE: 2,
        "x:y": 0,
    }


# --- Validation standards ----------------------------------------------------------------


def test_pair_counts_count_expert_topics_only() -> None:
    sections = [
        section("ASVS", "V1", "a", ["111-111", "222-222"], auto=["333-333"]),
        section("ASVS", "V2", "b", ["111-111"]),
        section("SAMM", "S1", "c", ["111-111"]),
    ]
    assert pair_counts(sections) == {"ASVS": 3, "SAMM": 1}


def test_walk_order_is_sorted_then_shuffled_with_the_seed() -> None:
    names = ["c", "a", "b", "d"]
    assert sorted(validation_walk_order(names)) == ["a", "b", "c", "d"]
    assert validation_walk_order(names) == validation_walk_order(list(reversed(names)))


def test_validation_takes_standards_that_fit_and_stops_at_the_minimum() -> None:
    # Whatever the walk order, "big" never fits under 17%, and "a" + "b" reach 15%.
    assert select_validation_standards({"a": 5, "b": 10, "big": 85}) == ["a", "b"]
    assert select_validation_standards({"a": 15, "big": 85}) == ["a"]


def test_validation_bounds_are_inclusive_whole_number_percentages() -> None:
    assert select_validation_standards({"a": 13, "big": 87}) == ["a"]
    assert select_validation_standards({"a": 17, "big": 83}) == ["a"]


def test_validation_skips_a_standard_without_pairs() -> None:
    # "zero" would always fit under 17%, but it has no anchor to validate on.
    assert select_validation_standards({"a": 15, "big": 85, "zero": 0}) == ["a"]


def test_validation_raises_when_no_walk_reaches_the_minimum() -> None:
    with pytest.raises(ValueError, match="no walk reaches"):
        select_validation_standards({"a": 10, "big": 90})
    with pytest.raises(ValueError, match="no walk reaches"):
        select_validation_standards({"a": 18, "big": 82})


# --- Id-only anchors ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "text", ["5.1.1.1", "7.1", "C6", "C10", "WSTG-ATHN-01", "WSTG-APPE-D", " C6 \n", "AC-2"]
)
def test_a_text_that_is_only_ids_is_id_only(text: str) -> None:
    assert is_id_only(text)


@pytest.mark.parametrize(
    "text",
    [
        "Authentication Cheat Sheet",  # a cheat sheet's "id" is a descriptive name
        "AC-11 MADE-UP LOCK",
        "Verify made-up TLS 1.2 settings.",
        "C6\nVerify a made-up thing.",
    ],
)
def test_a_text_with_words_left_is_not_id_only(text: str) -> None:
    assert not is_id_only(text)


def test_split_id_only_keeps_the_order_of_each_part() -> None:
    a = section("ASVS", "V1", "Verify a made-up thing.", ["111-111"])
    b = section("OWASP Proactive Controls", "C1", "C1", ["111-111"])
    c = section("OWASP Cheat Sheets", "Made-up Cheat Sheet", "Made-up Cheat Sheet", ["111-111"])
    assert split_id_only([a, b, c]) == ([a, c], [b])


# --- The data files ----------------------------------------------------------------------


def test_pair_rows_give_one_sorted_row_per_expert_topic() -> None:
    sections = [
        section("SAMM", "S1", "A made-up practice.", ["222-222", "111-111"], auto=["333-333"]),
        section("ASVS", "V1", "Verify a made-up thing.", ["111-111"]),
    ]
    rows = pair_rows(sections, ["SAMM"])
    assert [(r["split"], r["standard"], r["cre_id"]) for r in rows] == [
        ("train", "ASVS", "111-111"),
        ("val", "SAMM", "111-111"),
        ("val", "SAMM", "222-222"),
    ]
    assert rows[1]["gold_cre_ids"] == ["111-111", "222-222"]
    assert rows[1]["anchor"] == "A made-up practice."


def test_topic_rows_list_every_topic_with_its_sections_in_order() -> None:
    topics = [
        Topic("222-222", "Second", parent_cre_ids=["999-999", "111-111"]),
        Topic("111-111", "First"),
    ]
    sections = [
        section("SAMM", "S1", "practice", ["111-111"]),
        section("ASVS", "V2", "two", ["111-111"], auto=["222-222"]),
        section("ASVS", "V10", "ten", ["111-111"]),
    ]
    rows = topic_rows(topics, sections)
    assert [r["cre_id"] for r in rows] == ["111-111", "222-222"]
    assert [(s["standard"], s["section_id"]) for s in rows[0]["sections"]] == [
        ("ASVS", "V10"),
        ("ASVS", "V2"),
        ("SAMM", "S1"),
    ]
    assert rows[1] == {
        "cre_id": "222-222",
        "name": "Second",
        "parent_cre_ids": ["111-111", "999-999"],
        "sections": [],  # an automatic link never adds a section
    }


def test_jsonl_text_matches_records_write_jsonl_byte_for_byte(tmp_path: Path) -> None:
    rows: list[dict[str, Any]] = [{"b": "é", "a": [1, 2]}, {"z": None}]
    write_jsonl(tmp_path / "x.jsonl", rows)
    assert (tmp_path / "x.jsonl").read_bytes() == jsonl_text(rows).encode("utf-8")


# --- Topic texts for training ------------------------------------------------------------

TOPIC = topic_row(
    "111-111",
    "Made-up topic",
    [
        ("ASVS", "V1", "Verify a made-up thing."),
        ("ENISA", "E1", "A made-up control."),
        ("SAMM", "S1", "A made-up practice."),
        ("SAMM", "S2", "Verify a made-up thing."),  # a duplicate text
    ],
)


def test_training_topic_text_equals_build_topic_text_on_the_same_sections() -> None:
    sections = [
        section(s["standard"], s["section_id"], s["text"], ["111-111"]) for s in TOPIC["sections"]
    ]
    expected = build_topic_text(Topic("111-111", "Made-up topic"), sections, exclude_standard="")
    assert training_topic_text(TOPIC, frozenset()) == expected
    assert (
        expected
        == "Made-up topic\nVerify a made-up thing.\nA made-up control.\nA made-up practice."
    )


def test_training_topic_text_leaves_out_every_excluded_standard() -> None:
    text = training_topic_text(TOPIC, frozenset({"ASVS", "ENISA"}))
    assert text == "Made-up topic\nA made-up practice.\nVerify a made-up thing."


def test_training_topic_text_is_cut_like_the_eval_index() -> None:
    long = topic_row("111-111", "T", [("ASVS", "V1", "x" * (DEFAULT_MAX_CHARS + 50))])
    assert len(training_topic_text(long, frozenset())) == DEFAULT_MAX_CHARS


def test_corpus_for_leaves_out_validation_and_the_anchor_standard() -> None:
    empty = topic_row("222-222", "Name only", [])
    topics = [TOPIC, empty]
    validation = frozenset({"ENISA"})
    train_corpus = corpus_for(topics, "ASVS", validation)
    assert train_corpus == {
        "111-111": "Made-up topic\nA made-up practice.\nVerify a made-up thing.",
        "222-222": "Name only",
    }
    val_corpus = corpus_for(topics, None, validation)
    assert val_corpus["111-111"] == ("Made-up topic\nVerify a made-up thing.\nA made-up practice.")
    assert corpus_for(topics, "ENISA", validation) == val_corpus


# --- The build script on made-up data ----------------------------------------------------


def made_up_data() -> tuple[list[Section], list[Topic], list[str]]:
    """Six clean ASVS pairs, one SAMM pair (1 of 7 = 14%: validation), two leaky sections
    and one id-only WSTG section (no pair, but in the topic text)."""
    sections = [
        section("ASVS", f"V{i}", f"Verify made-up thing number {i}.", ["111-111"])
        for i in range(1, 7)
    ]
    sections += [
        section("ASVS", "V7", "Avoid CWE-79 in made-up code.", ["111-111"]),
        section("ASVS", "V8", "Made-up words with the made-up account control title.", ["222-222"]),
        section("SAMM", "S1", "A made-up practice.", ["222-222"], auto=["111-111"]),
        section(WSTG, "WSTG-MADE-01", "WSTG-MADE-01", ["222-222"]),
        section("CWE", "79", "Made-up weakness title", ["111-111"]),
        section("ISO 27001", "5.1", "Made-up control", ["111-111"]),
        section("NIST 800-53 v5", "AC-2 MADE-UP ACCOUNT CONTROL TITLE", "x", ["111-111"]),
    ]
    topics = [
        Topic("111-111", "First topic"),
        Topic("222-222", "Second topic"),
        Topic("333-333", "Empty"),
    ]
    return sections, topics, [NIST_CASE, CWE_CASE, ISO_CASE]


def test_build_writes_clean_pairs_topics_and_a_manifest() -> None:
    sections, topics, case_ids = made_up_data()
    texts, report = build(sections, topics, case_ids, "2026-12-05")
    pairs = [json.loads(line) for line in texts["pairs.jsonl"].splitlines()]
    topic_data = [json.loads(line) for line in texts["topics.jsonl"].splitlines()]
    manifest = json.loads(texts["manifest.json"])
    assert [(p["split"], p["section_id"]) for p in pairs] == [
        ("train", f"V{i}") for i in range(1, 7)
    ] + [("val", "S1")]
    assert [t["cre_id"] for t in topic_data] == ["111-111", "222-222", "333-333"]
    everything = texts["pairs.jsonl"] + texts["topics.jsonl"]
    for gone in ("CWE-79", "account control title", "Made-up weakness"):
        assert gone not in everything
    assert manifest["validation"]["standards"] == ["SAMM"]
    assert manifest["drops"]["by_rule"] == {"b": 0, "c": 0, "d": 1, "e": 1}
    assert manifest["per_standard"]["SAMM"]["automatic_links_not_used"] == 1
    assert not case_ids_in(texts["manifest.json"], case_ids)
    assert "| ASVS | V7 | d | CWE:79 |" in report
    assert "| ASVS | V8 | e | NIST 800-53 v5:AC-2 MADE-UP ACCOUNT CONTROL TITLE |" in report


def test_build_keeps_an_id_only_section_in_the_topic_text_but_not_as_an_anchor() -> None:
    sections, topics, case_ids = made_up_data()
    texts, report = build(sections, topics, case_ids, "2026-12-05")
    pairs = [json.loads(line) for line in texts["pairs.jsonl"].splitlines()]
    topic_data = {t["cre_id"]: t for t in map(json.loads, texts["topics.jsonl"].splitlines())}
    manifest = json.loads(texts["manifest.json"])
    assert WSTG not in {p["standard"] for p in pairs}
    assert {"standard": WSTG, "section_id": "WSTG-MADE-01", "text": "WSTG-MADE-01"} in topic_data[
        "222-222"
    ]["sections"]
    assert manifest["anchor_drops"]["sections"] == [
        {"standard": WSTG, "section_id": "WSTG-MADE-01"}
    ]
    assert manifest["per_standard"][WSTG] == {
        "split": "train",  # no pairs, so the validation walk skips it
        "anchor_sections": 0,
        "pairs": 0,
        "id_only_anchor_sections": 1,
        "id_only_pairs_not_made": 1,
        "topic_sections": 1,
        "dropped_sections": 0,
        "automatic_links_not_used": 0,
    }
    assert f"| {WSTG} | train | 0 | 0 | 1 (1) | 1 | 0 | 0 |" in report


def test_build_refuses_to_write_a_case_id_it_cannot_drop() -> None:
    sections, topics, case_ids = made_up_data()
    topics[2] = Topic("333-333", "A topic named after CWE:79")  # a name is never dropped
    with pytest.raises(ValueError, match="would contain an eval case id"):
        build(sections, topics, case_ids, "2026-12-05")


def test_the_report_never_prints_an_iso_title_held_in_a_case_id() -> None:
    sections, topics, _ = made_up_data()
    iso_case = "ISO 27001:5.10 Made-up secret control wording"
    sections.append(
        section(
            "ISO 27001",
            "5.10 Made-up secret control wording",
            "Made-up secret control wording",
            ["111-111"],
        )
    )
    sections.append(
        section("ASVS", "V9", "Has made-up secret control wording inside.", ["111-111"])
    )
    texts, report = build(sections, topics, [NIST_CASE, CWE_CASE, iso_case], "2026-12-05")
    assert "secret" not in report
    assert "secret" not in "".join(texts.values())
    assert "ISO 27001:5.10 [text omitted: licence]" in report


def test_the_module_imports_only_the_standard_library() -> None:
    """The notebook imports it after `pip install --no-deps`: no numpy, psycopg or torch."""
    code = (
        "import sys, compliance_mapper.training_pairs\n"
        "bad = {'numpy', 'psycopg', 'torch', 'sentence_transformers', 'transformers'}\n"
        "print(sorted(bad & {m.split('.')[0] for m in sys.modules}))\n"
    )
    repo = Path(__file__).resolve().parent.parent
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=repo
    )
    assert out.stdout.strip() == "[]"
