"""Tests for compliance_mapper/normalize.py: raw OpenCRE JSON -> contract rows, and checks."""

import json
from pathlib import Path
from typing import Any

from compliance_mapper import normalize as nz
from compliance_mapper.records import section_from_dict, topic_from_dict

RAW_FIXTURE = Path(__file__).parent / "fixtures" / "opencre_raw"


def cre_link(cre_id: str, ltype: str) -> dict[str, Any]:
    """A raw link to a CRE, shaped like the API's."""
    return {"document": {"doctype": "CRE", "id": cre_id, "name": "n", "tags": []}, "ltype": ltype}


def std_link(doc_id: str, name: str, ltype: str) -> dict[str, Any]:
    """A raw link to a standard section, shaped like the API's."""
    return {"document": {"doctype": "Standard", "id": doc_id, "name": name}, "ltype": ltype}


def section_doc(
    doc_id: str, section_id: str | None, section: str | None, links: list[dict[str, Any]]
) -> dict[str, Any]:
    """A raw standard section document, shaped like the API's."""
    return {
        "doctype": "Standard",
        "id": doc_id,
        "name": "STD",
        "sectionID": section_id,
        "section": section,
        "hyperlink": "https://h/" + doc_id,
        "tags": [],
        "links": links,
    }


# ---------------------------------------------------------------- topics


def test_parents_come_from_both_is_part_of_and_contains() -> None:
    cres: list[dict[str, Any]] = [
        {"id": "001-001", "name": "Root", "links": [cre_link("002-002", "Contains")]},
        {"id": "002-002", "name": "Child", "links": [cre_link("003-003", "Is Part Of")]},
        {"id": "003-003", "name": "Other root", "links": []},
    ]
    topics = {t["cre_id"]: t for t in nz.normalize_topics(cres)}
    assert topics["002-002"]["parent_cre_ids"] == ["001-001", "003-003"]
    assert topics["001-001"]["parent_cre_ids"] == []


def test_topic_row_matches_contract() -> None:
    cre = {
        "doctype": "CRE",
        "id": "616-305",
        "name": "Development processes for security",
        "links": [
            cre_link("155-155", "Is Part Of"),
            cre_link("999-002", "Related"),
            cre_link("999-001", "Related"),
            std_link("ASVS:V1:x", "ASVS", "Linked To"),
        ],
    }
    (row,) = nz.normalize_topics([cre])
    assert row == {
        "cre_id": "616-305",
        "name": "Development processes for security",
        "description": None,
        "parent_cre_ids": ["155-155"],
        "related_cre_ids": ["999-001", "999-002"],
        "tags": [],  # this raw CRE has no 'tags' key at all; 4 real CREs are like that
    }
    assert topic_from_dict(row).cre_id == "616-305"


def test_topics_sorted_and_repeats_counted() -> None:
    cres = [{"id": "b", "name": "B", "links": []}, {"id": "a", "name": "A", "links": []}]
    unique, repeats = nz.unique_cres(cres + [{"id": "a", "name": "A again", "links": []}])
    assert repeats == 1
    assert [t["cre_id"] for t in nz.normalize_topics(unique)] == ["a", "b"]
    assert nz.normalize_topics(unique)[0]["name"] == "A"


# ---------------------------------------------------------------- sections


def test_section_id_prefers_section_id_then_section() -> None:
    assert nz.section_id_for({"sectionID": "V1.1.1", "section": "text"}) == "V1.1.1"
    assert nz.section_id_for({"sectionID": None, "section": "CM-2 BASELINE"}) == "CM-2 BASELINE"
    assert nz.section_id_for({"sectionID": "", "section": "CM-2 BASELINE"}) == "CM-2 BASELINE"
    assert nz.section_id_for({}) == ""


def test_section_row_keeps_only_cre_links_sorted_and_unique() -> None:
    doc = section_doc(
        "STD:1:t:h",
        "1",
        "Text",
        [
            cre_link("200-002", "Linked To"),
            cre_link("100-001", "Automatically linked to"),
            cre_link("200-002", "Linked To"),
            std_link("OTHER:x", "OTHER", "Linked To"),
        ],
    )
    row = nz.normalize_section(doc)
    assert row == {
        "standard_name": "STD",
        "section_id": "1",
        "section_text": "Text",
        "hyperlink": "https://h/STD:1:t:h",
        "opencre_doc_id": "STD:1:t:h",
        "links": [
            {"cre_id": "100-001", "link_type": "Automatically linked to"},
            {"cre_id": "200-002", "link_type": "Linked To"},
        ],
    }
    assert section_from_dict(row).expert_cre_ids() == ["200-002"]


def test_missing_section_text_becomes_empty_string() -> None:
    row = nz.normalize_section(section_doc("STD:9", "9", None, []))
    assert row["section_text"] == ""


def test_exact_duplicates_merge_with_union_of_links() -> None:
    rows = [
        nz.normalize_section(section_doc("STD:1:b", "1", "Same", [cre_link("002", "Linked To")])),
        nz.normalize_section(section_doc("STD:1:a", "1", "Same", [cre_link("001", "Linked To")])),
        nz.normalize_section(section_doc("STD:0", "0", "Zero", [])),
    ]
    merged, stats = nz.merge_duplicate_sections(rows)
    assert [r["section_id"] for r in merged] == ["0", "1"]
    one = merged[1]
    assert one["opencre_doc_id"] == "STD:1:a"  # smallest doc id wins, not page order
    assert [link["cre_id"] for link in one["links"]] == ["001", "002"]
    assert stats["duplicate_rows_merged"] == 1
    assert stats["collision_keys"] == 0


def test_same_id_different_text_is_renamed_and_reported() -> None:
    rows = [
        nz.normalize_section(section_doc("STD:1:a", "1", "Text A", [cre_link("001", "Linked To")])),
        nz.normalize_section(
            section_doc("STD:1:a2", "1", "Text A", [cre_link("002", "Linked To")])
        ),
        nz.normalize_section(section_doc("STD:1:b", "1", "Text B", [])),
        nz.normalize_section(section_doc("STD:2", "2", "Fine", [])),
    ]
    merged, stats = nz.merge_duplicate_sections(rows)
    assert [r["section_id"] for r in merged] == ["1 Text A", "1 Text B", "2"]
    # The two exact copies of 'Text A' were merged first, keeping both links.
    assert [link["cre_id"] for link in merged[0]["links"]] == ["001", "002"]
    assert stats["duplicate_rows_merged"] == 1
    assert stats["collision_keys"] == 1
    assert stats["collision_rows_renamed"] == 2
    assert stats["unresolved_rows_dropped"] == 0
    assert stats["collisions"][0]["new_section_ids"] == ["1 Text A", "1 Text B"]


def test_rename_that_clashes_again_is_dropped_not_overwritten() -> None:
    rows = [
        nz.normalize_section(section_doc("STD:a", "1", "X", [])),
        nz.normalize_section(section_doc("STD:b", "1", "Y", [])),
        nz.normalize_section(section_doc("STD:c", "1 X", "other text", [])),
    ]
    merged, stats = nz.merge_duplicate_sections(rows)
    assert [r["section_id"] for r in merged] == ["1 Y"]
    assert stats["unresolved_rows_dropped"] == 2


def test_unique_docs_drops_repeated_doc_ids() -> None:
    docs = [section_doc("A", "1", "x", []), section_doc("A", "1", "x", [])]
    unique, repeats = nz.unique_docs(docs)
    assert len(unique) == 1
    assert repeats == 1


# ---------------------------------------------------------------- checks


def test_extra_and_missing_fields() -> None:
    docs = [{"id": "1", "name": "a", "description": "d"}, {"id": "2"}]
    assert nz.extra_fields(docs, frozenset({"id", "name"})) == {"description": 1}
    assert nz.missing_fields(docs, frozenset({"id", "name"})) == {"name": 1}


def test_standard_of_doc_id_prefers_longest_name() -> None:
    names = ["OWASP Top10 for LLM", "OWASP Top10 for L", "ASVS"]
    assert nz.standard_of_doc_id("OWASP Top10 for LLM:LLM01:x", names) == "OWASP Top10 for LLM"
    assert nz.standard_of_doc_id("ASVS:V1:x", names) == "ASVS"
    assert nz.standard_of_doc_id("CWE:1:x", names) == ""


def test_link_cross_check_counts_both_directions() -> None:
    sections = [
        section_doc("STD:1", "1", "a", [cre_link("100", "Linked To"), cre_link("200", "Linked To")])
    ]
    cres = [
        {"id": "100", "links": [std_link("STD:1", "STD", "Linked To")]},
        {"id": "300", "links": [std_link("STD:1", "STD", "Automatically linked to")]},
        {"id": "400", "links": [std_link("ELSE:1", "ELSE", "Linked To")]},
    ]
    check = nz.link_cross_check(
        nz.links_from_sections(sections), nz.links_from_cres(cres, {"STD"}), ["STD"]
    )
    assert check["in_both"] == 1
    assert check["only_standard_pages"] == 1
    assert check["only_all_cres"] == 1
    assert check["only_all_cres_by_ltype"] == {"Automatically linked to": 1}
    assert check["per_standard"]["STD"]["from_standard_pages"] == 2


def test_csv_parent_pairs_follow_column_depth() -> None:
    text = (
        "CRE 0,CRE 1,CRE 2,standard|name\n"
        ",,,\n"
        "001|Root,,,\n"
        ",002|Child,,\n"
        ",,003|Grandchild,\n"
        ",004|Child two,,\n"
        "005|Root two,,,\n"
    )
    pairs, ids, standard_rows = nz.csv_parent_pairs(text)
    assert pairs == {("001", "002"), ("002", "003"), ("001", "004")}
    assert ids == {"001", "002", "003", "004", "005"}
    assert standard_rows == 0


def test_missing_cre_ids() -> None:
    assert nz.missing_cre_ids({"a", "b", "c"}, {"b"}) == ["a", "c"]


# ---------------------------------------------------------------- real trimmed samples


def load_fixture(name: str) -> Any:
    """Load one trimmed real API response from tests/fixtures/opencre_raw/."""
    return json.loads((RAW_FIXTURE / name).read_text(encoding="utf-8"))


def test_real_cres_normalize_to_contract() -> None:
    cres = nz.cres_in_pages([load_fixture("all_cres.json")])
    topics = {t["cre_id"]: t for t in nz.normalize_topics(cres)}
    # 546-564 'Contains' 155-155, and 155-155 says it 'Is Part Of' 546-564: both agree.
    assert topics["155-155"]["parent_cre_ids"] == ["546-564"]
    assert topics["546-564"]["parent_cre_ids"] == []
    # 486-813 is only named in 546-564's 'Contains' list, but still gets its parent.
    assert nz.parent_index(cres)["486-813"] == {"546-564"}
    assert topics["155-155"]["related_cre_ids"] == ["326-704", "820-878"]
    assert topics["077-235"]["tags"] == []  # this real CRE has no 'tags' key
    assert all(t["description"] is None for t in topics.values())
    assert nz.extra_fields(cres, nz.KNOWN_CRE_FIELDS) == {}


def test_real_nist_section_uses_title_as_id() -> None:
    docs = nz.docs_in_standard_pages([load_fixture("standard_nist.json")])
    rows = [nz.normalize_section(d) for d in docs]
    assert rows[0]["section_id"] == "CM-2 BASELINE CONFIGURATION"
    assert rows[0]["section_text"] == "CM-2 BASELINE CONFIGURATION"
    assert rows[0]["links"] == [{"cre_id": "486-813", "link_type": "Linked To"}]


def test_real_cwe_doc_without_links_key() -> None:
    docs = nz.docs_in_standard_pages([load_fixture("standard_cwe.json")])
    rows = {r["section_id"]: r for r in (nz.normalize_section(d) for d in docs)}
    assert rows["1007"]["links"] == []
    assert len(rows["200"]["links"]) == 3


def test_etsi_shaped_shared_clause_numbers_are_kept_apart() -> None:
    """A real ETSI page's shape (four sections share clause 6.2.2), with invented titles:
    ETSI's own titles may not be committed (compliance_mapper/restricted.py)."""
    docs = nz.docs_in_standard_pages([load_fixture("standard_etsi.json")])
    merged, stats = nz.merge_duplicate_sections(nz.normalize_section(d) for d in docs)
    ids = [r["section_id"] for r in merged]
    assert "6.2.2 Example defence A" in ids
    assert "6.2.2 Example defence B" in ids
    assert "6.3.3" in ids  # unique ids are left exactly as the contract says
    assert len(merged) == len(docs)
    assert stats["collision_keys"] == 1
    assert stats["unresolved_rows_dropped"] == 0


def test_real_cre_csv_head() -> None:
    text = (RAW_FIXTURE / "cre_csv_head.csv").read_text(encoding="utf-8")
    pairs, ids, standard_rows = nz.csv_parent_pairs(text)
    assert ("546-564", "155-155") in pairs
    assert ("546-564", "803-457") in pairs
    assert "546-564" in ids
    assert standard_rows == 0
