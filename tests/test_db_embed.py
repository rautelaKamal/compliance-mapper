"""Embedding variants: built from the database, leakage-free, replaced atomically."""

import numpy as np
import pytest

from compliance_mapper.db import Connection, parse_vector_literal
from compliance_mapper.embed_topics import embed_variant
from compliance_mapper.embedding import FakeEmbedder
from compliance_mapper.records import Section

pytestmark = pytest.mark.db

SELECT_VARIANT = """
SELECT cre_id, topic_text, embedding::text FROM topic_embeddings
WHERE variant = %s AND model = %s ORDER BY cre_id
"""


def test_variant_exclude_asvs_has_no_asvs_text(
    loaded_db: Connection, tiny_sections: list[Section]
) -> None:
    report = embed_variant(loaded_db, FakeEmbedder(), "fake", "ASVS", batch_size=2)
    assert report["variant"] == "exclude:ASVS"
    assert report["n_texts"] == 5
    rows = loaded_db.execute(SELECT_VARIANT, ("exclude:ASVS", "fake")).fetchall()
    assert [r[0] for r in rows] == ["100-001", "100-002", "200-001", "200-002", "300-001"]
    stored = {cre_id: text for cre_id, text, _ in rows}
    asvs_texts = [s.section_text for s in tiny_sections if s.standard_name == "ASVS"]
    assert asvs_texts  # the fixture really has ASVS sections to leak
    for text in stored.values():
        for asvs_text in asvs_texts:
            assert asvs_text not in text
    # Other standards' expert-linked text is still there.
    assert "SC-28 PROTECTION OF INFORMATION AT REST" in stored["200-002"]
    assert "Missing Encryption of Sensitive Data" in stored["200-002"]


def test_stored_vectors_are_the_embeddings_of_the_stored_text(loaded_db: Connection) -> None:
    embedder = FakeEmbedder()
    embed_variant(loaded_db, embedder, "fake", "ASVS", batch_size=2)
    rows = loaded_db.execute(SELECT_VARIANT, ("exclude:ASVS", "fake")).fetchall()
    stored = np.vstack([parse_vector_literal(r[2]) for r in rows])
    assert np.array_equal(stored, embedder.embed([r[1] for r in rows]))


def test_re_embedding_replaces_only_that_variant(loaded_db: Connection) -> None:
    embedder = FakeEmbedder()
    embed_variant(loaded_db, embedder, "fake", "ASVS", batch_size=2)
    embed_variant(loaded_db, embedder, "fake", "CWE", batch_size=2)
    embed_variant(loaded_db, embedder, "fake", "ASVS", batch_size=3)
    counts = loaded_db.execute(
        "SELECT variant, count(*) FROM topic_embeddings GROUP BY variant ORDER BY variant"
    ).fetchall()
    assert counts == [("exclude:ASVS", 5), ("exclude:CWE", 5)]
    cwe = dict(
        (r[0], r[1]) for r in loaded_db.execute(SELECT_VARIANT, ("exclude:CWE", "fake")).fetchall()
    )
    assert "Missing Encryption of Sensitive Data" not in cwe["200-002"]
    assert "Verify that regulated private data is stored encrypted while at rest." in cwe["200-002"]


def test_unknown_standard_is_refused(loaded_db: Connection) -> None:
    with pytest.raises(ValueError, match="no sections"):
        embed_variant(loaded_db, FakeEmbedder(), "fake", "ASV", batch_size=2)
    assert loaded_db.execute("SELECT count(*) FROM topic_embeddings").fetchone() == (0,)
