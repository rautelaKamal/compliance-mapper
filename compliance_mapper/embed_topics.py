"""Build every topic's text for one held-out standard, embed it, store it as one variant.

A variant 'exclude:<X>' is a full copy of the topic index built WITHOUT standard X
(see compliance_mapper/topic_text.py). Search for X's sections reads only that variant,
so the index can never contain the text we are testing with.

The live service (week 3) has its own variant, topic_text.LIVE_VARIANT, built with every
standard's text by embed_live_variant. No eval reads it.

Step 6 (a fine-tuned bge-m3) stores its own copy of the same variants under its own model
NAME (e.g. 'step6-seed1'), loaded from a local folder (data/models/, never committed).
Rows are keyed by (cre_id, variant, model), so the base model's rows are never touched,
and search reads only the rows of the model it is given (compliance_mapper/search.py).
"""

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from compliance_mapper.db import Connection, vector_literal
from compliance_mapper.embedding import EMBED_DIM, Embedder
from compliance_mapper.loader import fetch_sections, fetch_standard_names, fetch_topics
from compliance_mapper.memory import mps_allocated_mb, peak_rss_mb
from compliance_mapper.records import Section, Topic
from compliance_mapper.topic_text import (
    LIVE_VARIANT,
    build_live_topic_text,
    build_topic_text,
    sections_by_topic,
    variant_name,
)

DELETE_VARIANT = "DELETE FROM topic_embeddings WHERE variant = %s AND model = %s"

INSERT_EMBEDDING = """
INSERT INTO topic_embeddings (cre_id, variant, model, topic_text, embedding)
VALUES (%s, %s, %s, %s, %s::vector)
"""


def variant_slug(variant: str) -> str:
    """Turn a variant label into a safe file-name part, e.g. 'exclude:NIST 800-53 v5'
    -> 'exclude-nist-800-53-v5' (used for results/embed_<slug>.json)."""
    return re.sub(r"[^a-z0-9]+", "-", variant.lower()).strip("-")


def require_known_standard(exclude_standard: str, known_standards: list[str]) -> None:
    """Stop if the standard to exclude has no sections in the database.

    A typo like 'ASV' would otherwise build an 'exclude:ASV' index that silently CONTAINS
    ASVS, which is exactly the leakage the variants exist to prevent.
    """
    if exclude_standard not in known_standards:
        raise ValueError(
            f"standard {exclude_standard!r} has no sections in the database; "
            f"known standards: {known_standards}"
        )


def topic_texts(
    topics: list[Topic], sections: list[Section], exclude_standard: str
) -> list[tuple[str, str]]:
    """Return (cre_id, topic_text) for every topic, built without exclude_standard.

    The text itself comes only from build_topic_text, the single place where the
    leakage rule is implemented.
    """
    linked = sections_by_topic(sections)
    return [
        (t.cre_id, build_topic_text(t, linked.get(t.cre_id, []), exclude_standard)) for t in topics
    ]


def batches(items: list[str], size: int) -> list[list[str]]:
    """Split a list into consecutive chunks of at most `size` items."""
    if size < 1:
        raise ValueError("batch size must be at least 1")
    return [items[i : i + size] for i in range(0, len(items), size)]


def embed_in_batches(embedder: Embedder, texts: list[str], batch_size: int) -> np.ndarray:
    """Embed texts a small batch at a time and stack the results into one matrix.

    Small batches keep peak memory low on an 8 GB laptop. The result must have
    EMBED_DIM columns because the table column is vector(1024).
    """
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    matrix = np.vstack([embedder.embed(chunk) for chunk in batches(texts, batch_size)])
    if matrix.shape != (len(texts), EMBED_DIM):
        raise ValueError(f"expected shape {(len(texts), EMBED_DIM)}, got {matrix.shape}")
    return matrix


def replace_variant(
    conn: Connection,
    variant: str,
    model_name: str,
    rows: list[tuple[str, str]],
    vectors: np.ndarray,
) -> None:
    """Replace all stored rows of (variant, model) with these (cre_id, text, vector) rows.

    Delete and insert run in one transaction: anyone searching sees either the complete
    old variant or the complete new one, never a half-written mix.
    """
    params = [
        (cre_id, variant, model_name, text, vector_literal(vector))
        for (cre_id, text), vector in zip(rows, vectors, strict=True)
    ]
    with conn.transaction():
        conn.execute(DELETE_VARIANT, (variant, model_name))
        with conn.cursor() as cur:
            cur.executemany(INSERT_EMBEDDING, params)


def embed_variant(
    conn: Connection,
    embedder: Embedder,
    model_name: str,
    exclude_standard: str,
    batch_size: int,
) -> dict[str, Any]:
    """Build, embed and store the 'exclude:<X>' variant from the database; return a report.

    Topics, sections and links are read from the database (the source of truth after
    loading). The report has the counts, timings and peak memory we must publish for
    every model run.
    """
    start = time.perf_counter()
    require_known_standard(exclude_standard, fetch_standard_names(conn))
    rows = topic_texts(fetch_topics(conn), fetch_sections(conn), exclude_standard)
    report = embed_and_store(
        conn, embedder, model_name, variant_name(exclude_standard), rows, batch_size
    )
    report["exclude_standard"] = exclude_standard
    report["total_seconds"] = round(time.perf_counter() - start, 3)
    return report


def live_topic_texts(topics: list[Topic], sections: list[Section]) -> list[tuple[str, str]]:
    """Return (cre_id, live topic text) for every topic: every standard's text included.

    Only for the live service's index (topic_text.LIVE_VARIANT), never for an eval.
    """
    linked = sections_by_topic(sections)
    return [(t.cre_id, build_live_topic_text(t, linked.get(t.cre_id, []))) for t in topics]


def embed_live_variant(
    conn: Connection, embedder: Embedder, model_name: str, batch_size: int
) -> dict[str, Any]:
    """Build, embed and store the live index (LIVE_VARIANT) from the database; return a report."""
    start = time.perf_counter()
    rows = live_topic_texts(fetch_topics(conn), fetch_sections(conn))
    report = embed_and_store(conn, embedder, model_name, LIVE_VARIANT, rows, batch_size)
    report["exclude_standard"] = None
    report["total_seconds"] = round(time.perf_counter() - start, 3)
    return report


def embed_and_store(
    conn: Connection,
    embedder: Embedder,
    model_name: str,
    variant: str,
    rows: list[tuple[str, str]],
    batch_size: int,
) -> dict[str, Any]:
    """Embed the (cre_id, text) rows, replace the stored (variant, model) rows, report.

    Shared by the eval variants and the live variant, so both are embedded and stored the
    same way. The report has the counts, timings and peak memory we publish for every
    model run.
    """
    texts = [text for _, text in rows]
    embed_start = time.perf_counter()
    vectors = embed_in_batches(embedder, texts, batch_size)
    embed_seconds = time.perf_counter() - embed_start

    replace_variant(conn, variant, model_name, rows, vectors)
    return {
        "variant": variant,
        "model": model_name,
        "batch_size": batch_size,
        "n_texts": len(texts),
        "embed_seconds": round(embed_seconds, 3),
        "texts_per_sec": round(len(texts) / embed_seconds, 2) if embed_seconds > 0 else None,
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "mps_allocated_mb": mps_allocated_mb(),
    }


def write_report(report: dict[str, Any], results_dir: Path, model_tag: str = "") -> Path:
    """Write the report to results/embed_<variant-slug>.json (sorted keys, 2-space indent).

    With a model_tag (a fine-tuned model's name, step 6) the file is
    results/embed_<model-tag-slug>_<variant-slug>.json instead, so it never overwrites
    the base model's report of the same variant.
    """
    prefix = f"embed_{variant_slug(model_tag)}_" if model_tag else "embed_"
    path = results_dir / f"{prefix}{variant_slug(report['variant'])}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


# Names a fine-tuned model may not be stored under: its rows would mix with (or replace)
# the base model's or the tests' fake rows.
FAKE_MODEL_NAME = "fake"


def refuse_reserved_model_name(model_name: str, base_model: str) -> None:
    """Raise ValueError if a fine-tuned model would be stored under a name already in use.

    embed_variant replaces every row of (variant, model name). Storing the fine-tuned
    vectors under the base model's id would silently overwrite the base index that every
    adopted step reads; under 'fake' they would mix with test rows.
    """
    reserved = {base_model, FAKE_MODEL_NAME}
    if not model_name.strip() or model_name in reserved:
        raise ValueError(
            f"--model-name {model_name!r} is reserved or empty; use a new name such as "
            "'step6-seed1' (reserved: " + ", ".join(sorted(reserved)) + ")"
        )


def require_local_model_dir(model_path: Path) -> list[Path]:
    """Check a fine-tuned model folder before loading it; return its .safetensors files.

    It must be an existing sentence-transformers folder (modules.json) with safetensors
    weights. Why check first: sentence-transformers reads a path that does not exist as a
    Hugging Face model id and would try to download it, and a folder holding only pickle
    weights (pytorch_model.bin) could run code when loaded.
    """
    if not model_path.is_dir():
        raise ValueError(f"model folder {model_path} does not exist")
    if not (model_path / "modules.json").is_file():
        raise ValueError(f"{model_path} has no modules.json: not a sentence-transformers folder")
    weights = sorted(model_path.rglob("*.safetensors"))
    if not weights:
        raise ValueError(f"{model_path} has no .safetensors weights")
    return weights


def file_sha256(path: Path) -> str:
    """The sha256 of one file, read in 1 MB chunks so a 1 GB weights file needs no 1 GB of RAM.

    Same value as `shasum -a 256 <file>`, so it can be compared with the hash recorded
    when the model was trained (docs/STEP6.md, run log).
    """
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weights_sha256s(model_path: Path) -> dict[str, str]:
    """{relative file name: sha256} of every .safetensors file in a fine-tuned model folder.

    Recorded next to the stored vectors and the cached candidates, so a number can be traced
    to the exact weights that made it after the folder is deleted (the disk holds one model
    at a time).
    """
    return {
        path.relative_to(model_path).as_posix(): file_sha256(path)
        for path in require_local_model_dir(model_path)
    }


# The only standards a fine-tuned model (step 6) may build an 'exclude:<X>' index for: the
# eval standards, which are kept out of its training data (docs/STEP6.md). Every other
# standard, ASVS included, may be in its training data, so it is never scored with it.
FINE_TUNED_EVAL_STANDARDS = ("NIST 800-53 v5", "ISO 27001", "CWE")


def refuse_trained_standards(exclude_standards: list[str]) -> None:
    """Raise ValueError if a fine-tuned model is asked to index a standard it may be trained on.

    Its index would then be scored on sections the model has already seen in training.
    """
    other = [s for s in exclude_standards if s not in FINE_TUNED_EVAL_STANDARDS]
    if other:
        raise ValueError(
            f"a fine-tuned model indexes only {', '.join(FINE_TUNED_EVAL_STANDARDS)}; "
            f"refused: {', '.join(other)} (it may be in the training data)"
        )
