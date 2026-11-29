"""Tests for the Phase-0 shared modules: records, topic text (leakage rule), fake embedder."""

from pathlib import Path

import numpy as np
import pytest

from compliance_mapper.embedding import FakeEmbedder
from compliance_mapper.records import read_sections, read_topics
from compliance_mapper.topic_text import build_topic_text, sections_by_topic, variant_name

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"


def test_fixture_reads_in_contract_format() -> None:
    topics = read_topics(FIXTURE / "topics.jsonl")
    sections = read_sections(FIXTURE / "sections.jsonl")
    assert len(topics) == 5
    assert len(sections) == 9
    assert all(t.description is None for t in topics)


def test_expert_cre_ids_ignores_automatic_links() -> None:
    sections = {s.section_id: s for s in read_sections(FIXTURE / "sections.jsonl")}
    assert sections["308"].expert_cre_ids() == []
    assert sections["311"].expert_cre_ids() == ["200-002"]


def test_topic_text_never_contains_held_out_standard() -> None:
    topics = {t.cre_id: t for t in read_topics(FIXTURE / "topics.jsonl")}
    sections = read_sections(FIXTURE / "sections.jsonl")
    grouped = sections_by_topic(sections)
    text = build_topic_text(topics["200-002"], grouped["200-002"], exclude_standard="ASVS")
    assert text.startswith("Encrypt data at rest")
    assert "SC-28 PROTECTION OF INFORMATION AT REST" in text
    assert "Missing Encryption of Sensitive Data" in text
    for s in sections:
        if s.standard_name == "ASVS":
            assert s.section_text not in text


def test_topic_text_is_cut_at_max_chars() -> None:
    topics = {t.cre_id: t for t in read_topics(FIXTURE / "topics.jsonl")}
    grouped = sections_by_topic(read_sections(FIXTURE / "sections.jsonl"))
    text = build_topic_text(topics["200-002"], grouped["200-002"], "ASVS", max_chars=10)
    assert len(text) == 10


def test_variant_name_requires_a_standard() -> None:
    assert variant_name("ASVS") == "exclude:ASVS"
    with pytest.raises(ValueError):
        variant_name("")


def test_fake_embedder_is_deterministic_and_normalised() -> None:
    emb = FakeEmbedder()
    a = emb.embed(["one time password login", "one time password login", "disk encryption"])
    assert a.shape == (3, 1024)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    assert np.allclose(a[0], a[1])
    assert float(a[0] @ a[2]) < float(a[0] @ a[1])
