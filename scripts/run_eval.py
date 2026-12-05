"""Run the eval for one held-out standard and write results/<run_name>.json.

Usage:
    uv run python -m scripts.run_eval --standard "ASVS" --run-name asvs-numpy-fake \
        --backend numpy --embedder fake [--limit N]

--backend numpy  brute-force in-memory search (no database needed)
--backend db     the Postgres search, compliance_mapper.search.make_db_search
--embedder fake  deterministic bag-of-words vectors (no download)
--embedder bge-m3  the real BAAI/bge-m3 model (needs `uv sync --extra embed`)

The result JSON is deterministic. Peak memory is printed to the terminal only, so it does
not make the result file differ between runs.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from compliance_mapper import config
from compliance_mapper.contracts import SearchFn
from compliance_mapper.db import Connection, connect
from compliance_mapper.embedding import BgeM3Embedder, Embedder, FakeEmbedder
from compliance_mapper.eval_cases import EvalCase, build_eval_cases
from compliance_mapper.fulltext import DEFAULT_NORMALIZATION, make_fulltext_search
from compliance_mapper.hybrid import DEFAULT_DEPTH, first_line, make_hybrid_search, same_text
from compliance_mapper.memory import mps_allocated_mb, peak_rss_mb
from compliance_mapper.nist_oscal import read_statements, title_plus_statement
from compliance_mapper.numpy_search import make_numpy_search
from compliance_mapper.records import read_sections, read_topics
from compliance_mapper.rrf import DEFAULT_RRF_K
from compliance_mapper.runner import format_table, run_eval, write_result
from compliance_mapper.search import make_db_search
from compliance_mapper.splits import SPLIT_PARTS, file_sha256, find_split, select_case_ids

K_MAX = 10
KEYWORD_QUERIES = {"same": same_text, "title": first_line}
QUERY_SECTION = "section"
QUERY_TITLE_STATEMENT = "title+statement"
NIST = "NIST 800-53 v5"
FAKE_MODEL_NAME = "fake"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command-line options (argv=None means the real command line)."""
    parser = argparse.ArgumentParser(description="Score search against OpenCRE expert links.")
    parser.add_argument("--standard", required=True, help='held-out standard, e.g. "ASVS"')
    parser.add_argument("--run-name", required=True, help="name of results/<run-name>.json")
    parser.add_argument("--backend", required=True, choices=["numpy", "db"])
    parser.add_argument("--embedder", required=True, choices=["fake", "bge-m3"])
    parser.add_argument("--limit", type=int, default=None, help="only the first N cases")
    parser.add_argument("--method", choices=["dense", "fulltext", "hybrid"], default="dense")
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K, help="hybrid: RRF k")
    parser.add_argument(
        "--depth", type=int, default=DEFAULT_DEPTH, help="hybrid: candidates per list"
    )
    parser.add_argument(
        "--fts-normalization", type=int, default=DEFAULT_NORMALIZATION, help="ts_rank flag"
    )
    parser.add_argument(
        "--fulltext-query",
        choices=list(KEYWORD_QUERIES),
        default="same",
        help="hybrid: full-text side sees the whole query (same) or its first line (title)",
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=list(SPLIT_PARTS),
        help="dev = tuning half; test = locked half; all = both (test, all: --final-test-run)",
    )
    parser.add_argument(
        "--final-test-run",
        action="store_true",
        help="required with --split test: the once-per-project scoring of the locked test half",
    )
    parser.add_argument(
        "--reason", default="", help="required with --final-test-run: why the test half is run"
    )
    parser.add_argument(
        "--splits-dir", type=Path, default=config.REPO_ROOT / "splits", help="split files"
    )
    parser.add_argument(
        "--query-text",
        choices=[QUERY_SECTION, QUERY_TITLE_STATEMENT],
        default=QUERY_SECTION,
        help="section = OpenCRE section text; title+statement = NIST title + OSCAL statement",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="folder with topics.jsonl and sections.jsonl (default: data/processed)",
    )
    parser.add_argument(
        "--results-dir", type=Path, default=config.RESULTS_DIR, help="where to write the JSON"
    )
    return parser.parse_args(argv)


def data_paths(data_dir: Path | None) -> tuple[Path, Path]:
    """Return (topics.jsonl, sections.jsonl) paths: the config defaults, or inside data_dir."""
    if data_dir is None:
        return config.TOPICS_JSONL, config.SECTIONS_JSONL
    return data_dir / "topics.jsonl", data_dir / "sections.jsonl"


def model_name_for(embedder_name: str) -> str:
    """Return the model name recorded in the result (and used to pick DB embedding rows)."""
    if embedder_name == "fake":
        return FAKE_MODEL_NAME
    return config.embed_model_name()


def make_embedder(embedder_name: str) -> Embedder:
    """Create the embedder; bge-m3 is only loaded here, when it is really asked for."""
    if embedder_name == "fake":
        return FakeEmbedder()
    return BgeM3Embedder(model_name=config.embed_model_name(), batch_size=config.embed_batch_size())


def print_memory() -> None:
    """Print peak memory (RSS, and Apple GPU memory when available) for this run."""
    line = f"peak RSS: {peak_rss_mb():.0f} MB"
    mps = mps_allocated_mb()
    if mps is not None:
        line += f", MPS allocated: {mps:.0f} MB"
    print(line)


def method_config(args: argparse.Namespace) -> dict[str, Any]:
    """The search method and its settings, recorded in the result and in dev-trials.log."""
    if args.method == "dense":
        return {"method": "dense"}
    if args.method == "fulltext":
        return {"method": "fulltext", "fts_normalization": args.fts_normalization}
    return {
        "method": "hybrid",
        "rrf_k": args.rrf_k,
        "depth": args.depth,
        "fts_normalization": args.fts_normalization,
        "fulltext_query": args.fulltext_query,
    }


def make_search(
    conn: Connection, embedder: Embedder, model_name: str, args: argparse.Namespace
) -> SearchFn:
    """Build the chosen database search: dense, full-text only, or the RRF hybrid."""
    if args.method == "dense":
        return make_db_search(conn, embedder, model_name)
    if args.method == "fulltext":
        return make_fulltext_search(conn, model_name, args.fts_normalization)
    return make_hybrid_search(
        conn,
        embedder,
        model_name,
        args.rrf_k,
        args.depth,
        args.fts_normalization,
        KEYWORD_QUERIES[args.fulltext_query],
    )


# The split parts that read TEST cases: "test", and "all" (= DEV + TEST, the week-1 runs).
TEST_READING_PARTS = ("test", "all")


def refuse_locked_test(part: str, final_test_run: bool, reason: str) -> None:
    """Stop unless a run that reads the TEST half is the declared final one (EVAL-RULES §4).

    The TEST half is locked: --split test, and --split all (which contains it), need
    --final-test-run and a non-empty --reason, which is written to
    results/test/test-runs.log. The same check guards scripts.cache_candidates and
    scripts.verify_candidates. DEV is not affected.
    """
    if part in TEST_READING_PARTS and not final_test_run:
        raise SystemExit(
            f"the TEST half is locked: --split {part} reads it; add --final-test-run "
            "(once per project)"
        )
    if part in TEST_READING_PARTS and not reason.strip():
        raise SystemExit("a TEST run needs --reason (it is written to results/test/test-runs.log)")


def refuse_existing_test_result(path: Path) -> None:
    """Stop before anything is loaded if this TEST result was already written (scored once).

    A second TEST scoring of the same run would overwrite the file and add a second log
    line; re-scoring is a deliberate act: the owner deletes the file first.
    """
    if path.exists():
        raise SystemExit(
            f"STOP: {path} exists: this TEST run was already scored. Nothing was run. To "
            "score it again, delete the file deliberately first (the log keeps the line)."
        )


def apply_split(
    cases: list[EvalCase], args: argparse.Namespace
) -> tuple[list[EvalCase], dict[str, Any]]:
    """Keep only the cases of the chosen split part, and describe the split for the result.

    The test half is locked: it is only scored with --final-test-run, and those results go
    to results/test/ and are logged in results/test/test-runs.log.
    """
    refuse_locked_test(args.split, args.final_test_run, args.reason)
    path, split = find_split(args.splits_dir, args.standard)
    keep = select_case_ids(split, args.split)
    known = {c.case_id for c in cases}
    unsplit = sorted(known - select_case_ids(split, "all"))
    if unsplit:
        print(f"note: {len(unsplit)} case(s) are in no split half and are skipped")
    info = {
        "part": args.split,
        "file": str(path.relative_to(config.REPO_ROOT))
        if path.is_relative_to(config.REPO_ROOT)
        else str(path),
        "sha256": file_sha256(path),
        "status": split.status,
    }
    return [c for c in cases if c.case_id in keep], info


def log_dev_trial(results_dir: Path, result: dict[str, Any]) -> None:
    """Append one JSON line per DEV run to results/dev-trials.log (EVAL-RULES section 8).

    Every setting tried is recorded automatically, failures included, so the number of
    comparisons behind any "win" is always visible.
    """
    line = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "run_name": result["run_name"],
        "config": result["config"],
        "n_cases": result["metrics"]["n_cases"],
        "recall@5": result["metrics"]["recall@5"],
        "recall@5_ci": result["metrics_ci"]["recall@5"],
    }
    log = results_dir / "dev-trials.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, sort_keys=True) + "\n")


def log_test_run(results_dir: Path, run_name: str, metrics: dict[str, Any], reason: str) -> None:
    """Append one line per TEST-half run, so every look at the test half is on record."""
    log = results_dir / "test" / "test-runs.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with log.open("a", encoding="utf-8") as f:
        f.write(f"{stamp}\t{run_name}\trecall@5={metrics['recall@5']:.4f}\treason={reason}\n")


def log_test_access(results_dir: Path, name: str, note: str, reason: str) -> None:
    """Append one line for a TEST-half step that reads TEST cases but scores nothing.

    Example: caching step 1b's TEST candidates for the LLM step. Same log and the same
    tab-separated form as log_test_run, with a short note in place of the recall@5 field.
    """
    log = results_dir / "test" / "test-runs.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with log.open("a", encoding="utf-8") as f:
        f.write(f"{stamp}\t{name}\t{note}\treason={reason}\n")


def apply_query_text(cases: list[EvalCase], mode: str, standard: str) -> list[EvalCase]:
    """Return the cases with the chosen query text.

    'section' keeps the OpenCRE section text. 'title+statement' (NIST only) appends the
    official OSCAL statement to each title; it needs data/processed/nist_statements.jsonl
    from scripts.fetch_nist_oscal.
    """
    if mode == QUERY_SECTION:
        return cases
    if standard != NIST:
        raise SystemExit(f"--query-text {mode} is only defined for {NIST}")
    statements = read_statements(config.PROCESSED_DIR / "nist_statements.jsonl")
    return [title_plus_statement(c, statements) for c in cases]


def main(argv: list[str] | None = None) -> int:
    """Build cases for the standard, run them through the chosen search, write and print."""
    args = parse_args(argv)
    refuse_locked_test(args.split, args.final_test_run, args.reason)
    if args.split == "test":
        refuse_existing_test_result(args.results_dir / "test" / f"{args.run_name}.json")
    topics_path, sections_path = data_paths(args.data_dir)
    sections = read_sections(sections_path)
    cases = build_eval_cases(sections, args.standard)
    if args.limit is not None:
        cases = cases[: args.limit]
    if not cases:
        raise SystemExit(f"no eval cases for standard {args.standard!r} in {sections_path}")
    cases = apply_query_text(cases, args.query_text, args.standard)
    cases, split_info = apply_split(cases, args)

    # Full-text search never embeds anything, so do not load a model for it (8 GB RAM);
    # it still reads the rows stored for args.embedder's model name.
    embedder = FakeEmbedder() if args.method == "fulltext" else make_embedder(args.embedder)
    model_name = model_name_for(args.embedder)
    run_config: dict[str, Any] = {
        "search": args.backend,
        "model": model_name,
        "query_text": args.query_text,
        "split": split_info,
        **method_config(args),
    }
    results_dir = args.results_dir / "test" if args.split == "test" else args.results_dir
    output_path = results_dir / f"{args.run_name}.json"

    if args.backend == "numpy":
        if args.method != "dense":
            raise SystemExit("the numpy backend only implements --method dense")
        search_fn = make_numpy_search(read_topics(topics_path), sections, embedder)
        result = run_eval(cases, search_fn, args.standard, K_MAX, args.run_name, run_config)
    else:
        with connect() as conn:
            search_fn = make_search(conn, embedder, model_name, args)
            result = run_eval(cases, search_fn, args.standard, K_MAX, args.run_name, run_config)

    write_result(result, output_path)
    if args.split in TEST_READING_PARTS:
        log_test_run(args.results_dir, args.run_name, result["metrics"], args.reason)
    if args.split == "dev":
        log_dev_trial(args.results_dir, result)
    print(format_table(result), end="")
    print(f"wrote {output_path}")
    print_memory()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
