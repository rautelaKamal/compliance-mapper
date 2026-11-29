"""Pure helpers of the DB code, tested without a database."""

import json
from pathlib import Path

import numpy as np
import pytest

from compliance_mapper.db import migration_files, parse_vector_literal, vector_literal
from compliance_mapper.embed_topics import (
    batches,
    embed_in_batches,
    require_known_standard,
    topic_texts,
    variant_slug,
    write_report,
)
from compliance_mapper.embedding import FakeEmbedder
from compliance_mapper.loader import link_rows, unknown_link_rows
from compliance_mapper.records import Link, Section, Topic


def test_vector_literal_format() -> None:
    assert vector_literal(np.array([0.5, -1.0, 0.375], dtype=np.float32)) == "[0.5,-1,0.375]"
    # 9 significant digits: tiny values use exponent form, which pgvector also accepts.
    assert vector_literal(np.array([2.0**-20], dtype=np.float32)) == "[9.53674316e-07]"


def test_vector_literal_round_trips_float32_exactly() -> None:
    vector = FakeEmbedder().embed(["one time password for admin login"])[0]
    assert np.array_equal(parse_vector_literal(vector_literal(vector)), vector)
    rng = np.random.default_rng(0)
    random_vector = rng.standard_normal(1024).astype(np.float32)
    assert np.array_equal(parse_vector_literal(vector_literal(random_vector)), random_vector)


def test_vector_literal_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        vector_literal(np.array([1.0, np.nan]))
    with pytest.raises(ValueError):
        vector_literal(np.array([1.0, np.inf]))
    with pytest.raises(ValueError):
        vector_literal(np.zeros((2, 2)))


def test_parse_vector_literal() -> None:
    assert parse_vector_literal("[1,2.5,-3]").tolist() == [1.0, 2.5, -3.0]
    assert parse_vector_literal("[]").shape == (0,)
    with pytest.raises(ValueError):
        parse_vector_literal("1,2")


def test_migration_files_sorted_by_name(tmp_path: Path) -> None:
    for name in ["010_b.sql", "002_a.sql", "001_core.sql", "notes.txt"]:
        (tmp_path / name).write_text("SELECT 1;")
    assert [p.name for p in migration_files(tmp_path)] == ["001_core.sql", "002_a.sql", "010_b.sql"]


def test_variant_slug() -> None:
    assert variant_slug("exclude:ASVS") == "exclude-asvs"
    assert variant_slug("exclude:NIST 800-53 v5") == "exclude-nist-800-53-v5"


def test_batches() -> None:
    assert batches(["a", "b", "c", "d", "e"], 2) == [["a", "b"], ["c", "d"], ["e"]]
    assert batches([], 3) == []
    with pytest.raises(ValueError):
        batches(["a"], 0)


def test_embed_in_batches_equals_one_big_call() -> None:
    embedder = FakeEmbedder()
    texts = ["login otp", "disk encryption", "event logging", "password", "keys"]
    assert np.array_equal(embed_in_batches(embedder, texts, 2), embedder.embed(texts))
    assert embed_in_batches(embedder, [], 2).shape == (0, 1024)


def test_embed_in_batches_rejects_wrong_dimension() -> None:
    with pytest.raises(ValueError, match="expected shape"):
        embed_in_batches(FakeEmbedder(dim=8), ["a"], 4)


def test_require_known_standard_refuses_typos() -> None:
    require_known_standard("ASVS", ["ASVS", "CWE"])
    with pytest.raises(ValueError, match="no sections"):
        require_known_standard("ASV", ["ASVS", "CWE"])


def test_topic_texts_excludes_held_out_standard(
    tiny_topics: list[Topic], tiny_sections: list[Section]
) -> None:
    texts = dict(topic_texts(tiny_topics, tiny_sections, "ASVS"))
    assert sorted(texts) == [t.cre_id for t in tiny_topics]
    asvs_texts = [s.section_text for s in tiny_sections if s.standard_name == "ASVS"]
    for text in texts.values():
        assert not any(asvs in text for asvs in asvs_texts)
    assert texts["200-001"] == "Cryptography"  # only an automatic link: never used


def test_link_rows_flattens_and_deduplicates() -> None:
    section = Section(
        "S",
        "1",
        "text",
        None,
        "S:1",
        [Link("100-002", "Linked To"), Link("100-001", "Linked To"), Link("100-002", "Linked To")],
    )
    assert link_rows([section]) == [
        ("S", "1", "100-001", "Linked To"),
        ("S", "1", "100-002", "Linked To"),
    ]


def test_unknown_link_rows() -> None:
    rows = [("S", "1", "100-001", "Linked To"), ("S", "1", "999-999", "Linked To")]
    assert unknown_link_rows(rows, [Topic("100-001", "Auth")]) == [rows[1]]


def test_write_report(tmp_path: Path) -> None:
    report = {"variant": "exclude:NIST 800-53 v5", "n_texts": 3}
    path = write_report(report, tmp_path)
    assert path.name == "embed_exclude-nist-800-53-v5.json"
    assert json.loads(path.read_text()) == report
