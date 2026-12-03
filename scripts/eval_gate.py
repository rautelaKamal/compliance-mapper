"""CI eval gate: fail the build if step-1b recall@5 on a fixed DEV subset drops.

Design and rules: docs/EVAL-GATE.md. Library: compliance_mapper/eval_gate.py.

Lead, once, on the laptop (in this order):
    uv run python -m scripts.eval_gate build-fixture      # no model: data/processed -> eval_gate/
    uv sync --all-extras                                  # not just embed: sync uninstalls the rest
    uv run python -m scripts.eval_gate download-model     # pinned revision (no-op if cached)
    HF_HUB_OFFLINE=1 uv run python -m scripts.eval_gate build-reference   # real model, CPU fp32
CI (.github/workflows/eval-gate.yml), or anyone locally:
    HF_HUB_OFFLINE=1 uv run python -m scripts.eval_gate check

Exit codes: 0 = pass, 1 = recall@5 below the threshold, 2 = refused (inputs not
trustworthy: a non-DEV case, TEST-half data, a stale fixture, the wrong model, ...).
Every command works on a throwaway database, never on the project database. Only
download-model uses the network (Hugging Face, pinned revision); the others read the
model from the local cache.
"""

import argparse
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from compliance_mapper.config import PROCESSED_DIR, REPO_ROOT, database_url
from compliance_mapper.embed_topics import embed_in_batches
from compliance_mapper.embedding import Embedder
from compliance_mapper.eval_cases import EvalCase, read_cases, write_cases
from compliance_mapper.eval_gate import (
    CASES_FILE,
    EMBED_BATCH_SIZE,
    GATE_COUNTS,
    GATE_DIR,
    MANIFEST_FILE,
    METRIC,
    QUERY_TEXT,
    REFERENCE_FILE,
    SECTION_QUERY_TEXT,
    SECTIONS_FILE,
    SPLITS_DIR,
    TOPICS_FILE,
    GateRefusal,
    LookupEmbedder,
    build_gate_cases,
    changed_cases,
    check_expected_revision,
    check_fixture,
    check_fixture_hashes,
    check_reference,
    check_same_cases,
    download_model,
    fixture_hashes,
    fixture_sections,
    fixture_topics,
    gate_case_ids,
    gate_passes,
    gate_threshold,
    load_pinned_model,
    load_vector_table,
    make_reference,
    measure,
    pinned_model,
    read_json,
    save_vector_table,
    split_case_ids,
    subset_rule,
    text_key,
    text_size_by_standard,
    throwaway_database,
    unique_topic_texts,
    write_json,
)
from compliance_mapper.memory import peak_rss_mb
from compliance_mapper.nist_oscal import OSCAL_COMMIT, read_statements
from compliance_mapper.records import (
    Section,
    Topic,
    read_sections,
    read_topics,
    section_to_dict,
    topic_to_dict,
    write_jsonl,
)
from compliance_mapper.splits import file_sha256

EmbedderFactory = Callable[[], Embedder]


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the sub-command and its folders (argv=None means the real command line)."""
    parser = argparse.ArgumentParser(description="CI eval gate (docs/EVAL-GATE.md).")
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("build-fixture", help="data/processed -> eval_gate/ (no model)")
    fixture.add_argument("--data-dir", type=Path, default=PROCESSED_DIR)
    download = commands.add_parser("download-model", help="fetch the pinned model files")
    download.add_argument("--expect-revision", default=None, help="refuse if not the pinned one")
    commands.add_parser("build-reference", help="real model on CPU: vectors + reference.json")
    check = commands.add_parser("check", help="the CI gate (needs HF_HUB_OFFLINE=1)")
    check.add_argument("--expect-revision", default=None, help="refuse if not the pinned one")
    for sub in (fixture, check, commands.choices["build-reference"]):
        sub.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
        sub.add_argument("--gate-dir", type=Path, default=GATE_DIR)
    return parser.parse_args(argv)


def today_utc() -> str:
    """Today's date in UTC, e.g. '2026-12-03', recorded in the files the gate writes."""
    return datetime.now(UTC).date().isoformat()


def display_path(path: Path) -> str:
    """A path relative to the repo when it is inside it (so files carry no home folder)."""
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else path.name


def read_fixture(gate_dir: Path) -> tuple[list[Topic], list[Section], list[EvalCase]]:
    """Read the committed fixture: topics, index sections and the gate cases."""
    for name in (TOPICS_FILE, SECTIONS_FILE, CASES_FILE):
        if not (gate_dir / name).exists():
            raise GateRefusal(f"missing {gate_dir / name}; run build-fixture first")
    topics = read_topics(gate_dir / TOPICS_FILE)
    sections = read_sections(gate_dir / SECTIONS_FILE)
    return topics, sections, read_cases(gate_dir / CASES_FILE)


# --- build-fixture --------------------------------------------------------------------


def make_manifest(
    data_dir: Path,
    splits_dir: Path,
    counts: dict[str, int],
    topics: list[Topic],
    sections: list[Section],
    cases: list[EvalCase],
    n_left_out: int,
    today: str,
) -> dict[str, Any]:
    """Describe how the fixture was made, with the SHA-256 of every source file."""
    sources = [data_dir / n for n in ("topics.jsonl", "sections.jsonl", "nist_statements.jsonl")]
    sources += sorted(splits_dir.glob("*.json"))
    per_standard: dict[str, int] = {}
    for case in cases:
        per_standard[case.standard_name] = per_standard.get(case.standard_name, 0) + 1
    return {
        "made_by": "uv run python -m scripts.eval_gate build-fixture",
        "date": today,
        "subset_rule": subset_rule(counts),
        "cases_per_standard": dict(sorted(per_standard.items())),
        "query_text": {
            standard: QUERY_TEXT.get(standard, SECTION_QUERY_TEXT) for standard in sorted(counts)
        },
        "nist_statements": f"usnistgov/oscal-content@{OSCAL_COMMIT} (public domain / CC0)",
        "index_rule": (
            "every section with text and an expert link, expert links only, EXCEPT every "
            "section that is a TEST case of any split file (no TEST-half data in CI) and "
            "every section of ISO 27001, Cloud Controls Matrix and ETSI (their text may not "
            "be committed: compliance_mapper/restricted.py)"
        ),
        "n_topics": len(topics),
        "n_sections": len(sections),
        "n_sections_left_out_as_test_half": n_left_out,
        "text_by_standard": text_size_by_standard(sections),
        "sources_sha256": {display_path(path): file_sha256(path) for path in sources},
    }


def run_build_fixture(
    data_dir: Path, splits_dir: Path, gate_dir: Path, counts: dict[str, int], today: str
) -> dict[str, Any]:
    """Write eval_gate/{topics,sections,cases}.jsonl and manifest.json from local data.

    Needs data/processed/{topics,sections,nist_statements}.jsonl and no model. Refuses if
    a reference already exists: a new fixture needs a new reference.
    """
    if (gate_dir / REFERENCE_FILE).exists():
        raise GateRefusal(f"{gate_dir / REFERENCE_FILE} exists; delete it to rebuild the fixture")
    topics = fixture_topics(read_topics(data_dir / "topics.jsonl"))
    all_sections = read_sections(data_dir / "sections.jsonl")
    test_ids = split_case_ids(splits_dir, "test")
    sections = fixture_sections(all_sections, test_ids)
    statements = read_statements(data_dir / "nist_statements.jsonl")
    cases = build_gate_cases(sections, gate_case_ids(splits_dir, counts), statements)
    check_fixture(sections, cases, splits_dir, counts)
    n_left_out = sum(1 for s in all_sections if f"{s.standard_name}:{s.section_id}" in test_ids)
    write_jsonl(gate_dir / TOPICS_FILE, (topic_to_dict(t) for t in topics))
    write_jsonl(gate_dir / SECTIONS_FILE, (section_to_dict(s) for s in sections))
    write_cases(gate_dir / CASES_FILE, cases)
    manifest = make_manifest(
        data_dir, splits_dir, counts, topics, sections, cases, n_left_out, today
    )
    write_json(gate_dir / MANIFEST_FILE, manifest)
    return manifest


# --- build-reference ------------------------------------------------------------------


def run_build_reference(
    gate_dir: Path,
    splits_dir: Path,
    db_url: str,
    make_embedder: EmbedderFactory,
    model: dict[str, Any],
    counts: dict[str, int],
    today: str,
) -> dict[str, Any]:
    """Embed every topic text once, commit the vectors, measure the gate, write the reference.

    The measurement after embedding is the SAME function `check` runs (compliance_mapper.
    eval_gate.measure, with the vectors read back from disk), so CI compares like with
    like. db_url must be an empty database (the CLI makes a throwaway one).
    """
    topics, sections, cases = read_fixture(gate_dir)
    check_fixture(sections, cases, splits_dir, counts)
    load_start = time.perf_counter()
    embedder = make_embedder()
    load_seconds = time.perf_counter() - load_start
    texts = unique_topic_texts(topics, sections, sorted(counts))
    embed_start = time.perf_counter()
    matrix = embed_in_batches(embedder, texts, EMBED_BATCH_SIZE)
    embed_seconds = time.perf_counter() - embed_start
    save_vector_table(gate_dir, [text_key(text) for text in texts], matrix, model)
    keys, stored, _model = load_vector_table(gate_dir)
    measure_start = time.perf_counter()
    measured = measure(
        db_url, topics, sections, cases, LookupEmbedder(keys, stored), embedder, model["id"]
    )
    run = {
        "n_topic_texts": len(texts),
        "model_load_seconds": round(load_seconds, 1),
        "embed_seconds": round(embed_seconds, 1),
        "measure_seconds": round(time.perf_counter() - measure_start, 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }
    reference = make_reference(measured, model, counts, fixture_hashes(gate_dir), today, run)
    write_json(gate_dir / REFERENCE_FILE, reference)
    return reference


# --- check ----------------------------------------------------------------------------


def require_offline() -> None:
    """Refuse unless HF_HUB_OFFLINE=1: check and build-reference make no network call.

    huggingface_hub reads this variable once, when it is imported; with it set, every
    Hub request raises instead of going out (sentence-transformers would otherwise ask
    the Hub about the local model folder), and the model comes from the local cache.
    """
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise GateRefusal("set HF_HUB_OFFLINE=1: the gate must not contact the Hugging Face Hub")


def verdict_lines(
    measured: dict[str, Any], reference: dict[str, Any], threshold: float, passed: bool
) -> list[str]:
    """The lines the gate prints: measured, reference, tolerance, threshold, PASS/FAIL."""
    model = reference["model"]
    counts = ", ".join(f"{s} {v['n_cases']}" for s, v in measured["per_standard"].items())
    lines = [
        f"eval gate: step-1b {METRIC} on {len(measured['cases'])} DEV cases ({counts})",
        f"  measured   {measured['value']:.4f}",
        f"  reference  {reference['value']:.4f}  (eval_gate/{REFERENCE_FILE}, "
        f"{reference['date']}, {model['id']}@{str(model['revision'])[:7]}, "
        f"{model['device']} {model['dtype']})",
        f"  tolerance  {reference['tolerance']:.4f}  (one case's worth)",
        f"  threshold  {threshold:.4f}",
        f"  result     {'PASS' if passed else 'FAIL'}",
    ]
    for standard, values in measured["per_standard"].items():
        before = reference["per_standard"].get(standard, {}).get(METRIC)
        lines.append(f"  {standard}: {values[METRIC]:.4f} (reference {before})")
    if measured["retriever"] != reference["retriever"]:
        lines.append(f"  note: retriever settings now {measured['retriever']}")
        lines.append(f"        but the reference used {reference['retriever']}")
    if measured["value"] > reference["value"] + reference["tolerance"]:
        lines.append(
            "  note: above the reference by more than the tolerance. A real gain must be "
            "scored on DEV (docs/EVAL-RULES.md section 6) before the reference is rebuilt."
        )
    return lines


@dataclass(frozen=True)
class GateInputs:
    """Everything the gate measures with, read from eval_gate/ and already checked."""

    reference: dict[str, Any]
    topics: list[Topic]
    sections: list[Section]
    cases: list[EvalCase]
    index_embedder: LookupEmbedder
    model: dict[str, Any]


def load_checked_inputs(
    gate_dir: Path, splits_dir: Path, model: dict[str, Any], counts: dict[str, int]
) -> GateInputs:
    """Read the reference and the fixture and refuse unless every check passes.

    Checked, in order: reference.json exists; every fixture file is the one the reference
    was made from (SHA-256); no fixture section is a TEST case; every case is a DEV case
    and the cases are exactly the subset rule's; the reference and the vectors were made
    with `model`; the reference scored exactly these cases. Runs before any database or
    model is touched, so a refusal is fast and nothing is measured on untrusted inputs.
    """
    if not (gate_dir / REFERENCE_FILE).exists():
        raise GateRefusal(f"missing {gate_dir / REFERENCE_FILE}; run build-reference first")
    reference = read_json(gate_dir / REFERENCE_FILE)
    check_fixture_hashes(gate_dir, reference.get("fixture_sha256", {}))
    topics, sections, cases = read_fixture(gate_dir)
    check_fixture(sections, cases, splits_dir, counts)
    check_reference(reference, model, len(cases))
    check_same_cases(reference, cases)
    keys, matrix, vector_model = load_vector_table(gate_dir)
    if vector_model != model:
        raise GateRefusal(f"vectors.json was made with {vector_model}, not {model}")
    lookup = LookupEmbedder(keys, matrix)
    return GateInputs(reference, topics, sections, cases, lookup, model)


def run_check(inputs: GateInputs, db_url: str, make_query_embedder: EmbedderFactory) -> int:
    """Measure step 1b on the checked gate cases and print the verdict: 0 pass, 1 fail.

    db_url must be an empty database (the CLI makes a throwaway one).
    """
    reference = inputs.reference
    start = time.perf_counter()
    query_embedder = make_query_embedder()
    measured = measure(
        db_url,
        inputs.topics,
        inputs.sections,
        inputs.cases,
        inputs.index_embedder,
        query_embedder,
        inputs.model["id"],
    )
    threshold = gate_threshold(reference["value"], reference["tolerance"])
    passed = gate_passes(measured["value"], threshold)
    print("\n".join(verdict_lines(measured, reference, threshold, passed)))
    changes = changed_cases(reference["cases"], measured["cases"])
    if changes:
        print(f"  {len(changes)} case(s) changed since the reference:")
        print("\n".join(f"    {line}" for line in changes))
    seconds = time.perf_counter() - start
    print(f"  {seconds:.0f} s (model load + measure), peak RSS {peak_rss_mb():.0f} MB")
    return 0 if passed else 1


# --- main -----------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run one sub-command; print REFUSED and return 2 when the inputs are not trustworthy."""
    args = parse_args(argv)
    try:
        if args.command == "build-fixture":
            manifest = run_build_fixture(
                args.data_dir, args.splits_dir, args.gate_dir, GATE_COUNTS, today_utc()
            )
            print(f"wrote {args.gate_dir}: gate cases {manifest['cases_per_standard']}")
            print(f"{manifest['n_sections']} index sections, {manifest['n_topics']} topics")
            return 0
        if args.command == "download-model":
            check_expected_revision(args.expect_revision)
            print(f"model files in {download_model(local_files_only=False)}")
            return 0
        if args.command == "build-reference":
            require_offline()
            with throwaway_database(database_url()) as db_url:
                reference = run_build_reference(
                    args.gate_dir,
                    args.splits_dir,
                    db_url,
                    partial(load_pinned_model, True),
                    pinned_model(),
                    GATE_COUNTS,
                    today_utc(),
                )
            print(f"reference {METRIC} = {reference['value']:.4f} on {reference['n_cases']} cases")
            print(f"run: {reference['run']}")
            return 0
        require_offline()
        check_expected_revision(args.expect_revision)
        inputs = load_checked_inputs(args.gate_dir, args.splits_dir, pinned_model(), GATE_COUNTS)
        with throwaway_database(database_url()) as db_url:
            return run_check(inputs, db_url, partial(load_pinned_model, True))
    except GateRefusal as exc:
        print(f"REFUSED: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
