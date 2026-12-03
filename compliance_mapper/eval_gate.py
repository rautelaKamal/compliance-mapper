"""CI eval gate: re-measure the adopted retriever (step 1b) on a small, fixed DEV subset.

docs/EVAL-GATE.md explains the design. In short:

- WHAT: recall@5 of step 1b (dense bge-m3 + Postgres full-text on the query's first line,
  fused with RRF) on N = 82 DEV cases must not fall below the committed reference minus
  one case's worth (1/N).
- WHICH CASES: for each standard, its DEV case ids from the committed split files, sorted
  by sha256("<seed>:<case_id>"), the first n kept (select_gate_case_ids). The rule and the
  counts were fixed before any gate number existed, and the gate refuses to run on any
  other set of cases.
- NO TEST-HALF DATA: the committed fixture leaves out every section that is a TEST case of
  any split file, so CI never sees a TEST query or a TEST answer (fixture_sections).
- SAME CODE AS A SCORED RUN: loader.load_records -> embed_topics.embed_variant ->
  hybrid.make_hybrid_search -> runner.run_eval, on a throwaway database, each standard
  searched in its own 'exclude:<X>' variant.
- VECTORS: the topic vectors were made once by the real model on CPU and are committed.
  LookupEmbedder hands them back by text. A changed topic text has no stored vector, so
  the gate refuses (rebuild the reference) instead of silently re-embedding. Query
  vectors are computed live by the real model.
"""

import hashlib
import json
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from compliance_mapper.config import REPO_ROOT
from compliance_mapper.db import apply_migrations, connect
from compliance_mapper.embed_topics import embed_variant, topic_texts
from compliance_mapper.embedding import EMBED_DIM, BgeM3Embedder, Embedder
from compliance_mapper.eval_cases import EvalCase, build_eval_cases
from compliance_mapper.fulltext import DEFAULT_NORMALIZATION
from compliance_mapper.hybrid import DEFAULT_DEPTH, first_line, make_hybrid_search
from compliance_mapper.loader import load_records
from compliance_mapper.metrics import recall_at_k
from compliance_mapper.nist_oscal import title_plus_statement
from compliance_mapper.records import EXPERT_LINK, Link, Section, Topic
from compliance_mapper.restricted import is_restricted
from compliance_mapper.rrf import DEFAULT_RRF_K
from compliance_mapper.runner import SCORE_DECIMALS, compute_metrics, run_eval
from compliance_mapper.splits import file_sha256, find_split, read_split_file, standard_of

# --- Where the committed fixture lives -------------------------------------------------
GATE_DIR = REPO_ROOT / "eval_gate"
SPLITS_DIR = REPO_ROOT / "splits"
TOPICS_FILE = "topics.jsonl"  # cre_id + name of every topic
SECTIONS_FILE = "sections.jsonl"  # the index text: expert-linked sections, no TEST half
CASES_FILE = "cases.jsonl"  # the 82 gate cases (query text + gold topics)
MANIFEST_FILE = "manifest.json"  # how the fixture was made (build-fixture)
VECTORS_FILE = "vectors.npy"  # topic vectors, float32, one row per unique topic text
VECTOR_KEYS_FILE = "vectors.json"  # sha256 of the text behind each row, and the model
REFERENCE_FILE = "reference.json"  # the adopted value and the tolerance (build-reference)
FIXTURE_FILES = (
    TOPICS_FILE,
    SECTIONS_FILE,
    CASES_FILE,
    MANIFEST_FILE,
    VECTORS_FILE,
    VECTOR_KEYS_FILE,
)

# --- The subset rule, fixed on 2026-12-03 before any gate number was computed -----------
NIST = "NIST 800-53 v5"
SUBSET_SEED = "eval-gate-2026-12-03"
# Combined DEV (NIST 150 + ISO 27001 46 + CWE 58 = 254 cases, splits/*.json) scaled to
# 100 cases, each standard keeping its share: 100*150/254 = 59.06, 100*46/254 = 18.11,
# 100*58/254 = 22.83, rounded to 59 + 18 + 23 = 100. Then ISO 27001 was dropped (owner,
# 2026-12-03: its text may not be committed, compliance_mapper/restricted.py), leaving
# 59 + 23 = 82 cases. NIST and CWE keep the same cases: each standard's pick is its own.
GATE_COUNTS: dict[str, int] = {"CWE": 23, NIST: 59}
# NIST's official query is title + OSCAL statement (EVAL-RULES section 2); the others
# use their OpenCRE section text.
QUERY_TEXT = {NIST: "title+statement"}
SECTION_QUERY_TEXT = "section"

# --- The metric and the tolerance -----------------------------------------------------
METRIC_K = 5
METRIC = f"recall@{METRIC_K}"
K_MAX = 10  # runner.run_eval always reports recall@10, so it needs at least 10 results
TOLERANCE_CASES = 1  # the gate allows a drop of at most one case's worth (1/N)

# --- The embedding model, pinned ------------------------------------------------------
MODEL_ID = "BAAI/bge-m3"
# refs/main in the local Hugging Face cache (2026-11-29). The scored runs loaded the model
# by name and did not record which files they read (the cache also holds a converted
# model.safetensors from the Hub's refs/pr/130), so the gate never compares with them: its
# reference is built from exactly these pinned files and the gate compares only with that.
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
# Only the files sentence-transformers reads for this model (from the revision's file
# list). The repo also holds a 2.3 GB ONNX copy, images and ColBERT/sparse heads we
# never use, so they are not downloaded.
MODEL_FILES = (
    "modules.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
    "config.json",
    "pytorch_model.bin",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
)
MODEL_DEVICE = "cpu"  # fp32 on CPU, the same on the lead's laptop and on the CI runner
MAX_SEQ_LENGTH = 512  # BgeM3Embedder's default, used by every scored run
EMBED_BATCH_SIZE = 16  # config.embed_batch_size()'s default, used by every scored run

# The server's maintenance database: throwaway databases are created and dropped from
# there, so the gate never even connects to the project database.
MAINTENANCE_DB = "postgres"


class GateRefusal(Exception):
    """The gate's inputs cannot be trusted (not DEV, stale fixture, wrong model, ...).

    The gate then measures nothing: a number from untrusted inputs would mean nothing.
    """


# --- Subset rule ----------------------------------------------------------------------


def gate_order_key(case_id: str) -> str:
    """Return the fixed pseudo-random sort key of a case: sha256 of '<seed>:<case_id>'.

    A hash, not random.Random, so the order never depends on the Python version.
    """
    return hashlib.sha256(f"{SUBSET_SEED}:{case_id}".encode()).hexdigest()


def select_gate_case_ids(dev_ids: Iterable[str], standard: str, n: int) -> list[str]:
    """Return n of one standard's DEV case ids: the first n in gate_order_key order.

    The result is sorted by case_id. Raises ValueError if the standard has fewer than n
    DEV cases. The same DEV list always gives the same n ids, in any input order.
    """
    own = sorted({case_id for case_id in dev_ids if standard_of(case_id) == standard})
    if len(own) < n:
        raise ValueError(f"{standard!r} has {len(own)} DEV cases, the gate needs {n}")
    ranked = sorted(own, key=lambda case_id: (gate_order_key(case_id), case_id))
    return sorted(ranked[:n])


def gate_case_ids(splits_dir: Path, counts: dict[str, int]) -> list[str]:
    """Apply the subset rule to every gate standard's DEV half; return all ids, sorted.

    Only split.dev is read, so a TEST case can never be selected.
    """
    ids: list[str] = []
    for standard in sorted(counts):
        _path, split = find_split(splits_dir, standard)
        ids.extend(select_gate_case_ids(split.dev, standard, counts[standard]))
    return sorted(ids)


def subset_rule(counts: dict[str, int]) -> dict[str, Any]:
    """Describe the subset rule in words and values, for manifest.json and reference.json."""
    return {
        "source": "the DEV half of the committed split files (splits/*.json) only",
        "rule": "per standard, sort its DEV case ids by sha256('<seed>:<case_id>') "
        "and keep the first n",
        "seed": SUBSET_SEED,
        "counts": dict(sorted(counts.items())),
        "n": sum(counts.values()),
        "fixed": "2026-12-03, before any gate number was computed",
    }


# --- DEV-only and no-TEST-data checks -------------------------------------------------


def case_id_of(section: Section) -> str:
    """Return the case id a section has (or would have) as an eval case."""
    return f"{section.standard_name}:{section.section_id}"


def split_case_ids(splits_dir: Path, part: str) -> set[str]:
    """Return the 'dev' or 'test' case ids of every committed split file, together."""
    if part not in ("dev", "test"):
        raise ValueError(f"part must be 'dev' or 'test', got {part!r}")
    ids: set[str] = set()
    for path in sorted(splits_dir.glob("*.json")):
        split = read_split_file(path)
        ids.update(split.dev if part == "dev" else split.test)
    return ids


def check_dev_only(case_ids: Sequence[str], splits_dir: Path) -> None:
    """Refuse unless every case id is in the DEV half of a committed split file.

    Only counts are printed, never ids, so a TEST case's text cannot reach a CI log.
    """
    dev = split_case_ids(splits_dir, "dev")
    test = split_case_ids(splits_dir, "test")
    n_test = sum(1 for case_id in case_ids if case_id in test)
    n_unsplit = sum(1 for case_id in case_ids if case_id not in dev and case_id not in test)
    if n_test or n_unsplit:
        raise GateRefusal(
            f"every gate case must be a DEV case: {n_test} are TEST-half cases and "
            f"{n_unsplit} are in no split file"
        )


def check_subset_rule(case_ids: Sequence[str], splits_dir: Path, counts: dict[str, int]) -> None:
    """Refuse unless the cases are exactly what the subset rule picks from the splits.

    So the subset cannot be hand-picked, and a changed split file is noticed.
    """
    if sorted(case_ids) != gate_case_ids(splits_dir, counts):
        raise GateRefusal(
            "the gate cases are not exactly the subset rule's choice from the DEV halves "
            "of splits/*.json; rebuild the fixture (scripts/eval_gate.py build-fixture)"
        )


def check_no_test_sections(sections: Sequence[Section], splits_dir: Path) -> None:
    """Refuse if any fixture section is a TEST case of any split file."""
    test = split_case_ids(splits_dir, "test")
    n_test = sum(1 for section in sections if case_id_of(section) in test)
    if n_test:
        raise GateRefusal(f"the fixture holds {n_test} TEST-half section(s); it must hold none")


def check_no_restricted_sections(sections: Sequence[Section]) -> None:
    """Refuse if any fixture section belongs to a restricted standard (restricted.py)."""
    n_restricted = sum(1 for section in sections if is_restricted(section.standard_name))
    if n_restricted:
        raise GateRefusal(
            f"the fixture holds {n_restricted} section(s) of a restricted standard; it must "
            "hold none (compliance_mapper/restricted.py)"
        )


def check_fixture(
    sections: Sequence[Section],
    cases: Sequence[EvalCase],
    splits_dir: Path,
    counts: dict[str, int],
) -> None:
    """Run every fixture check: no TEST sections, no restricted standard, DEV-only cases,
    exactly the rule's cases."""
    check_no_test_sections(sections, splits_dir)
    check_no_restricted_sections(sections)
    case_ids = [case.case_id for case in cases]
    check_dev_only(case_ids, splits_dir)
    check_subset_rule(case_ids, splits_dir, counts)


# --- Building the fixture (lead, once, from data/processed) ---------------------------


def fixture_topics(topics: Iterable[Topic]) -> list[Topic]:
    """Keep only what topic text needs from each topic: its id and its name.

    OpenCRE topics have no description; parents, related topics and tags are not used by
    the index, so they are left out of the committed fixture.
    """
    return [Topic(cre_id=t.cre_id, name=t.name) for t in sorted(topics, key=lambda t: t.cre_id)]


def fixture_sections(sections: Iterable[Section], test_ids: set[str]) -> list[Section]:
    """Keep the sections that can shape the index, minus every TEST-half case and every
    section of a restricted standard.

    A section can only reach topic text if it has text and an expert link
    (topic_text.build_topic_text), so only those are kept, with their expert links only.
    A section that is a TEST case of any split file is left out entirely: its text is a
    TEST query and its links are a TEST answer key, and neither may be in CI. A section
    of a restricted standard (ISO 27001, Cloud Controls Matrix, ETSI;
    compliance_mapper/restricted.py) is left out too: its text may not be committed. The
    OpenCRE doc id (which repeats the text) is dropped; the hyperlink is kept as the
    source reference.
    """
    kept: list[Section] = []
    for section in sections:
        expert = section.expert_cre_ids()
        if (
            not expert
            or not section.section_text.strip()
            or case_id_of(section) in test_ids
            or is_restricted(section.standard_name)
        ):
            continue
        kept.append(
            Section(
                standard_name=section.standard_name,
                section_id=section.section_id,
                section_text=section.section_text,
                hyperlink=section.hyperlink,
                opencre_doc_id="",
                links=[Link(cre_id=cre_id, link_type=EXPERT_LINK) for cre_id in expert],
            )
        )
    return sorted(kept, key=lambda s: (s.standard_name, s.section_id))


def build_gate_cases(
    sections: Sequence[Section], case_ids: Sequence[str], statements: dict[str, str]
) -> list[EvalCase]:
    """Build the eval case of every gate case id, with its standard's official query text.

    Cases come from eval_cases.build_eval_cases (the scored runs' function); NIST cases
    get title + OSCAL statement (nist_oscal.title_plus_statement). Raises ValueError if
    a case id has no case in the sections.
    """
    wanted = set(case_ids)
    cases: list[EvalCase] = []
    for standard in sorted({standard_of(case_id) for case_id in wanted}):
        for case in build_eval_cases(sections, standard):
            if case.case_id not in wanted:
                continue
            uses_statement = QUERY_TEXT.get(standard) == "title+statement"
            cases.append(title_plus_statement(case, statements) if uses_statement else case)
    missing = wanted - {case.case_id for case in cases}
    if missing:
        raise ValueError(f"{len(missing)} gate case id(s) have no case in the sections")
    return sorted(cases, key=lambda case: case.case_id)


def text_size_by_standard(sections: Iterable[Section]) -> dict[str, dict[str, int]]:
    """Count the sections and characters of each standard's text in the fixture.

    Written to manifest.json so anyone can see exactly how much of each standard's text
    the repository holds.
    """
    sizes: dict[str, dict[str, int]] = {}
    for section in sections:
        size = sizes.setdefault(section.standard_name, {"sections": 0, "characters": 0})
        size["sections"] += 1
        size["characters"] += len(section.section_text)
    return dict(sorted(sizes.items()))


# --- Committed topic vectors ----------------------------------------------------------


def text_key(text: str) -> str:
    """Return the sha256 of a topic text: the key its stored vector is found by."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def unique_topic_texts(
    topics: list[Topic], sections: list[Section], standards: Sequence[str]
) -> list[str]:
    """Return every distinct topic text of the 'exclude:<X>' variants, first seen first.

    The texts come from embed_topics.topic_texts, the function embed_variant uses, so they
    are exactly the texts the gate will need vectors for. Most topics have the same text
    in every variant, so each text is embedded once.
    """
    seen: set[str] = set()
    texts: list[str] = []
    for standard in standards:
        for _cre_id, text in topic_texts(topics, sections, standard):
            if text not in seen:
                seen.add(text)
                texts.append(text)
    return texts


class LookupEmbedder:
    """An Embedder that returns vectors the real model made earlier, found by text.

    build-reference embeds every topic text once with the real model (CPU, fp32) and
    commits the vectors. In CI, embed_variant asks this class for the vectors of the
    topic texts it built; each text is looked up by its sha256. A text with no stored
    vector means the topic text changed since the reference was made, so it refuses.
    """

    def __init__(self, keys: list[str], matrix: np.ndarray) -> None:
        if matrix.shape != (len(keys), EMBED_DIM):
            raise ValueError(f"expected shape {(len(keys), EMBED_DIM)}, got {matrix.shape}")
        self.dim = EMBED_DIM
        self.rows = {key: index for index, key in enumerate(keys)}
        self.matrix = matrix

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return the stored vector of each text, in order; refuse if one is missing."""
        keys = [text_key(text) for text in texts]
        missing = sum(1 for key in keys if key not in self.rows)
        if missing:
            raise GateRefusal(
                f"{missing} topic text(s) have no committed vector: the topic text changed "
                "since the reference was made. Re-run build-reference (and re-score on DEV "
                "if retrieval changed)."
            )
        if not keys:
            return np.zeros((0, self.dim), dtype=np.float32)
        selected: np.ndarray = self.matrix[[self.rows[key] for key in keys]]
        return selected


def save_vector_table(
    gate_dir: Path, keys: list[str], matrix: np.ndarray, model: dict[str, Any]
) -> None:
    """Write vectors.npy (float32 matrix) and vectors.json (row keys and the model)."""
    np.save(gate_dir / VECTORS_FILE, np.asarray(matrix, dtype=np.float32), allow_pickle=False)
    meta = {"dim": int(matrix.shape[1]), "keys": keys, "model": model, "n": len(keys)}
    write_json(gate_dir / VECTOR_KEYS_FILE, meta)


def load_vector_table(gate_dir: Path) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """Read vectors.npy and vectors.json back: (row keys, matrix, model description)."""
    matrix = np.load(gate_dir / VECTORS_FILE, allow_pickle=False)
    meta = read_json(gate_dir / VECTOR_KEYS_FILE)
    return list(meta["keys"]), np.asarray(matrix, dtype=np.float32), dict(meta["model"])


# --- The pinned real model ------------------------------------------------------------


def pinned_model() -> dict[str, Any]:
    """Describe the real embedding setup the reference and the gate must both use."""
    return {
        "id": MODEL_ID,
        "revision": MODEL_REVISION,
        "device": MODEL_DEVICE,
        "dtype": "float32",
        "max_seq_length": MAX_SEQ_LENGTH,
        "batch_size": EMBED_BATCH_SIZE,
    }


def check_expected_revision(expected: str | None) -> None:
    """Refuse if the workflow's cache key names another revision than the code pins."""
    if expected is not None and expected != MODEL_REVISION:
        raise GateRefusal(f"expected revision {expected!r}, but the code pins {MODEL_REVISION!r}")


def download_model(local_files_only: bool) -> Path:
    """Return the local folder of the pinned model files, downloading them if allowed.

    huggingface_hub.snapshot_download with a full commit hash never follows a moving
    branch, and allow_patterns fetches only MODEL_FILES. With local_files_only=True it
    makes no network call: it returns the cached folder or refuses.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        folder = snapshot_download(
            MODEL_ID,
            revision=MODEL_REVISION,
            allow_patterns=list(MODEL_FILES),
            local_files_only=local_files_only,
        )
    except LocalEntryNotFoundError as exc:
        raise GateRefusal(
            f"{MODEL_ID}@{MODEL_REVISION} is not (completely) in the Hugging Face cache; "
            "run: uv run python -m scripts.eval_gate download-model"
        ) from exc
    return Path(folder)


def load_pinned_model(local_files_only: bool) -> BgeM3Embedder:
    """Load the pinned bge-m3 files with the project's BgeM3Embedder: CPU, fp32.

    The model is loaded from the local snapshot folder, so the revision is the pinned one
    whatever the Hub's 'main' branch says today.
    """
    folder = download_model(local_files_only)
    return BgeM3Embedder(
        model_name=str(folder),
        batch_size=EMBED_BATCH_SIZE,
        max_seq_length=MAX_SEQ_LENGTH,
        device=MODEL_DEVICE,
    )


# --- A throwaway database -------------------------------------------------------------


@contextmanager
def throwaway_database(server_url: str) -> Iterator[str]:
    """Create an empty, uniquely named database on the server; yield its URL; drop it.

    load_records replaces every topic and section of the database it is given, so the
    gate must never run on the project database. CREATE and DROP are sent through the
    server's maintenance database ('postgres').
    """
    admin_url = make_conninfo(server_url, dbname=MAINTENANCE_DB)
    name = f"eval_gate_{uuid4().hex[:12]}"
    with psycopg.connect(admin_url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        yield make_conninfo(server_url, dbname=name)
    finally:
        with psycopg.connect(admin_url, autocommit=True) as admin:
            admin.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
            )


# --- Measuring ------------------------------------------------------------------------


def retriever_config() -> dict[str, Any]:
    """The step-1b settings the gate searches with (the modules' defaults, as scored)."""
    return {
        "method": "hybrid",
        "rrf_k": DEFAULT_RRF_K,
        "depth": DEFAULT_DEPTH,
        "fts_normalization": DEFAULT_NORMALIZATION,
        "fulltext_query": "title",
    }


def run_config(model_name: str, standard: str) -> dict[str, Any]:
    """The config recorded in each standard's run_eval result."""
    return {
        "search": "db",
        "model": model_name,
        "query_text": QUERY_TEXT.get(standard, SECTION_QUERY_TEXT),
        "split": {"part": "dev", "subset": "eval gate"},
        **retriever_config(),
    }


def case_outcomes(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return each case's recall@5 and first-hit rank, sorted by case_id."""
    rows: list[dict[str, Any]] = []
    for result in results:
        for record in result["cases"]:
            retrieved = [cre_id for cre_id, _score in record["retrieved"]]
            recall = recall_at_k(retrieved, record["gold_cre_ids"], METRIC_K)
            rows.append(
                {
                    "case_id": record["case_id"],
                    "first_hit_rank": record["first_hit_rank"],
                    METRIC: round(recall, SCORE_DECIMALS),
                }
            )
    return sorted(rows, key=lambda row: str(row["case_id"]))


def summarize(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Combine per-standard run_eval results into the gate's numbers.

    The gate value is recall@5 over ALL gate cases together (like combined DEV), computed
    by runner.compute_metrics from the same retrieved lists as the per-case outcomes.
    """
    records = [record for result in results for record in result["cases"]]
    per_standard = {
        result["config"]["standard"]: {
            "n_cases": result["metrics"]["n_cases"],
            METRIC: result["metrics"][METRIC],
        }
        for result in results
    }
    return {
        "value": float(compute_metrics(records, K_MAX)[METRIC]),
        "per_standard": dict(sorted(per_standard.items())),
        "retriever": retriever_config(),
        "cases": case_outcomes(results),
    }


def measure(
    db_url: str,
    topics: list[Topic],
    sections: list[Section],
    cases: list[EvalCase],
    index_embedder: Embedder,
    query_embedder: Embedder,
    model_name: str,
) -> dict[str, Any]:
    """Build the gate index in an EMPTY database and score the gate cases with step 1b.

    Every step is the function a scored run uses:
    1. apply the migrations and load topics and sections (loader.load_records);
    2. for each gate standard X, build the 'exclude:X' variant (embed_topics.embed_variant),
       with index_embedder handing back the committed topic vectors;
    3. search each standard's cases with step 1b (hybrid.make_hybrid_search, full-text on
       the first line) and score them (runner.run_eval, which refuses cases from another
       standard than the held-out one).
    """
    standards = sorted({case.standard_name for case in cases})
    results: list[dict[str, Any]] = []
    with connect(db_url) as conn:
        apply_migrations(conn)
        load_records(conn, topics, sections)
        for standard in standards:
            embed_variant(conn, index_embedder, model_name, standard, EMBED_BATCH_SIZE)
        search = make_hybrid_search(
            conn,
            query_embedder,
            model_name,
            DEFAULT_RRF_K,
            DEFAULT_DEPTH,
            DEFAULT_NORMALIZATION,
            first_line,
        )
        for standard in standards:
            own = [case for case in cases if case.standard_name == standard]
            config = run_config(model_name, standard)
            results.append(run_eval(own, search, standard, K_MAX, "eval-gate", config))
    return summarize(results)


# --- Deciding -------------------------------------------------------------------------


def tolerance_for(n_cases: int) -> float:
    """One case's worth of recall@5: TOLERANCE_CASES / n_cases (1/82 for the 82 gate cases)."""
    if n_cases < 1:
        raise ValueError("the gate needs at least one case")
    return round(TOLERANCE_CASES / n_cases, SCORE_DECIMALS)


def gate_threshold(reference_value: float, tolerance: float) -> float:
    """Return reference - tolerance, rounded like every metric (6 decimals).

    Rounding matters: 0.13 - 0.01 is 0.12000000000000001 in floating point, which would
    fail a measured 0.12 that is exactly on the threshold.
    """
    return round(reference_value - tolerance, SCORE_DECIMALS)


# The reference, the tolerance and the threshold are each rounded to 6 decimals, so the
# threshold can sit up to 1.5e-6 above "reference - exactly one case". Without slack, a
# loss of exactly one case could fail for some references (for example 5 cases' worth out
# of 82: 0.04878 against a threshold of 0.048781). 2e-6 covers that and is a tiny fraction
# of a case (2e-6 * 82 = 0.00016 cases), so a loss of more than one case still fails.
ROUNDING_SLACK = 2e-6


def gate_passes(measured: float, threshold: float) -> bool:
    """The gate passes when the measured value (6 decimals) is at or above the threshold,
    allowing ROUNDING_SLACK for the 6-decimal rounding of reference, tolerance and threshold.
    """
    return round(measured, SCORE_DECIMALS) >= threshold - ROUNDING_SLACK


def changed_cases(
    reference_cases: Sequence[dict[str, Any]], measured_cases: Sequence[dict[str, Any]]
) -> list[str]:
    """Return one line per DEV case whose recall@5 differs from the reference.

    Printed by the gate so a failure (or a surprise gain) can be traced to its cases.
    """
    before = {row["case_id"]: row for row in reference_cases}
    lines: list[str] = []
    for row in measured_cases:
        old = before.get(row["case_id"])
        if old is None or old[METRIC] == row[METRIC]:
            continue
        lines.append(
            f"{row['case_id']}: {METRIC} {old[METRIC]} -> {row[METRIC]} "
            f"(first hit rank {old['first_hit_rank']} -> {row['first_hit_rank']})"
        )
    return lines


def make_reference(
    measured: dict[str, Any],
    model: dict[str, Any],
    counts: dict[str, int],
    hashes: dict[str, str],
    today: str,
    run: dict[str, Any],
) -> dict[str, Any]:
    """Build reference.json: the adopted value on the gate subset and how it was made."""
    n_cases = len(measured["cases"])
    tolerance = tolerance_for(n_cases)
    return {
        "made_by": "HF_HUB_OFFLINE=1 uv run python -m scripts.eval_gate build-reference",
        "date": today,
        "metric": METRIC,
        "value": measured["value"],
        "tolerance": tolerance,
        "tolerance_rule": (
            f"one case's worth: {TOLERANCE_CASES}/n_cases. Reference and gate use the same "
            "committed topic vectors and CPU fp32 query vectors, so only float rounding "
            "differences between two CPUs remain; they can at most flip a rare near-tie."
        ),
        "threshold": gate_threshold(measured["value"], tolerance),
        "n_cases": n_cases,
        "per_standard": measured["per_standard"],
        "subset_rule": subset_rule(counts),
        "model": model,
        "retriever": measured["retriever"],
        "fixture_sha256": hashes,
        "run": run,
        "cases": measured["cases"],
    }


def fixture_hashes(gate_dir: Path) -> dict[str, str]:
    """Return the SHA-256 of every fixture file, recorded in reference.json."""
    return {name: file_sha256(gate_dir / name) for name in FIXTURE_FILES}


def check_fixture_hashes(gate_dir: Path, expected: dict[str, str]) -> None:
    """Refuse if any fixture file is missing or differs from the one the reference used."""
    for name in FIXTURE_FILES:
        path = gate_dir / name
        if not path.exists():
            raise GateRefusal(f"missing fixture file {path}")
        if file_sha256(path) != expected.get(name):
            raise GateRefusal(
                f"{name} differs from the file the reference was made from; "
                "re-run build-reference after changing the fixture"
            )


def check_reference(reference: dict[str, Any], model: dict[str, Any], n_cases: int) -> None:
    """Refuse if the reference was made with another model setup or another tolerance."""
    if reference.get("model") != model:
        raise GateRefusal(f"reference.json was made with {reference.get('model')}, not {model}")
    if reference.get("tolerance") != tolerance_for(n_cases):
        raise GateRefusal("reference.json's tolerance is not one case's worth of the gate cases")


def check_same_cases(reference: dict[str, Any], cases: Sequence[EvalCase]) -> None:
    """Refuse unless reference.json scored exactly the fixture's cases."""
    recorded = sorted(str(row["case_id"]) for row in reference.get("cases", []))
    if recorded != sorted(case.case_id for case in cases):
        raise GateRefusal("reference.json and cases.jsonl do not list the same cases")


# --- Small file helpers ---------------------------------------------------------------


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Write JSON with sorted keys and 2-space indent, so re-runs diff cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    """Read one JSON object from a file."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data
