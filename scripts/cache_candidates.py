"""Cache each query's top-50 candidates from the current kept retriever (step 1b).

Run: uv run python -m scripts.cache_candidates                 # DEV (the default)
     uv run python -m scripts.cache_candidates --split test --final-test-run --reason "..."

Retriever (docs/ABLATION.md, step 1b): RRF (k=60, depth 50) of dense bge-m3 on the full
query and Postgres full-text on the title only; NIST query = title + OSCAL statement.
Writes data/processed/candidates/step1b/<standard>.jsonl (DEV) or
data/processed/candidates/step1b-test/<standard>.jsonl (TEST), one line per case:
{case_id, standard, query_text, gold_cre_ids, candidates: [[cre_id, rrf_score], ...]}.

The TEST half is locked (EVAL-RULES section 4): --split test needs --final-test-run and a
--reason, and each standard cached gets a line in results/test/test-runs.log. TEST
candidates go to their own folder, so DEV files are never mixed with them.

This runs in its own process and loads only bge-m3; the reranker runs in a separate
process afterwards (scripts.rerank_candidates), so the two models are never in memory
together. As a consistency check, the cached top 10 must equal the step-1b result files
of the same half (DEV: results/; TEST: results/test/, written by run_eval first).
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from compliance_mapper import config
from compliance_mapper.db import connect
from compliance_mapper.embedding import BgeM3Embedder
from compliance_mapper.eval_cases import EvalCase, build_eval_cases
from compliance_mapper.hybrid import first_line, make_hybrid_search
from compliance_mapper.memory import mps_allocated_mb, peak_rss_mb
from compliance_mapper.nist_oscal import read_statements, title_plus_statement
from compliance_mapper.records import read_sections, write_jsonl
from compliance_mapper.splits import find_split, select_case_ids
from scripts.run_eval import log_test_access, refuse_locked_test

NIST = "NIST 800-53 v5"
STANDARDS = [NIST, "ISO 27001", "CWE"]
DEPTH = 50
RRF_K = 60
CANDIDATE_DIR = config.PROCESSED_DIR / "candidates" / "step1b"  # DEV
TEST_CANDIDATE_DIR = config.PROCESSED_DIR / "candidates" / "step1b-test"
# The step-1b result files the cached top 10 is checked against, per half. The TEST names
# are the run names of the final TEST run (docs/TEST-RUN.md); they live in results/test/.
STEP1B_RESULTS = {
    NIST: "w2_dev_s1b_hybrid-rrf60-fts-title_nist",
    "ISO 27001": "w2_dev_s1b_hybrid-rrf60-fts-title_iso-27001",
    "CWE": "w2_dev_s1b_hybrid-rrf60-fts-title_cwe",
}
STEP1B_TEST_RESULTS = {
    NIST: "w2_test_s1b_hybrid-rrf60-fts-title_nist",
    "ISO 27001": "w2_test_s1b_hybrid-rrf60-fts-title_iso-27001",
    "CWE": "w2_test_s1b_hybrid-rrf60-fts-title_cwe",
}
SPLIT_PARTS = ("dev", "test")


def slug_of(standard: str) -> str:
    """File-name form of a standard name: 'NIST 800-53 v5' -> 'nist-800-53-v5'."""
    return re.sub(r"[^a-z0-9]+", "-", standard.lower()).strip("-")


def candidate_dir(part: str) -> Path:
    """Where one half's candidate files live: step1b/ for DEV, step1b-test/ for TEST."""
    return TEST_CANDIDATE_DIR if part == "test" else CANDIDATE_DIR


def step1b_result_path(standard: str, part: str) -> Path:
    """The step-1b result file of one standard and half, for the top-10 check."""
    if part == "test":
        return config.RESULTS_DIR / "test" / f"{STEP1B_TEST_RESULTS[standard]}.json"
    return config.RESULTS_DIR / f"{STEP1B_RESULTS[standard]}.json"


def split_cases(standard: str, part: str) -> list[EvalCase]:
    """One half's cases of one standard, with the official query text (EVAL-RULES section 2)."""
    cases = build_eval_cases(read_sections(config.SECTIONS_JSONL), standard)
    _, split = find_split(config.REPO_ROOT / "splits", standard)
    keep = select_case_ids(split, part)
    cases = [c for c in cases if c.case_id in keep]
    if standard == NIST:
        statements = read_statements(config.PROCESSED_DIR / "nist_statements.jsonl")
        cases = [title_plus_statement(c, statements) for c in cases]
    return cases


def top10_mismatches(rows: list[dict[str, Any]], standard: str, part: str = "dev") -> int:
    """Count cases whose cached top 10 differs from the step-1b result file of the same half."""
    path = step1b_result_path(standard, part)
    stored = {
        c["case_id"]: [r[0] for r in c["retrieved"]] for c in json.loads(path.read_text())["cases"]
    }
    return sum(1 for r in rows if [c[0] for c in r["candidates"][:10]] != stored[r["case_id"]])


def refuse_missing_step1b(part: str) -> None:
    """Stop before anything is loaded unless every step-1b result file of this half exists.

    The cached top 10 is checked against them (top10_mismatches), so they come first.
    """
    missing = []
    for standard in STANDARDS:
        path = step1b_result_path(standard, part)
        if not path.exists():
            missing.append(str(path))
    if missing:
        raise SystemExit(f"run step 1b on this half first; missing: {', '.join(missing)}")


def refuse_existing_test_candidates(out_dir: Path) -> None:
    """Stop before anything is loaded if TEST candidates were cached already (once only).

    A second run would rewrite them and add a second set of test-runs.log lines; doing it
    again is a deliberate act: the owner deletes the files first.
    """
    existing = [p.name for p in sorted(out_dir.glob("*.jsonl"))]
    if existing:
        raise SystemExit(
            f"STOP: TEST candidates already cached ({', '.join(existing)} in {out_dir}). "
            "Nothing was run. To cache them again, delete these files deliberately first."
        )


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """The command-line options (argv=None reads sys.argv)."""
    parser = argparse.ArgumentParser(description="Cache step 1b's top-50 candidates per case")
    parser.add_argument(
        "--split",
        choices=SPLIT_PARTS,
        default="dev",
        help="dev = tuning half (default); test = locked half (needs --final-test-run)",
    )
    parser.add_argument(
        "--final-test-run",
        action="store_true",
        help="unlock the TEST half: only for the one final run (EVAL-RULES section 4)",
    )
    parser.add_argument(
        "--reason", default="", help="required with --final-test-run: why the test half is read"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Retrieve and cache the candidates for every case of one half of NIST, ISO 27001, CWE."""
    args = parse_args(argv)
    refuse_locked_test(args.split, args.final_test_run, args.reason)
    out_dir = candidate_dir(args.split)
    if args.split == "test":
        refuse_existing_test_candidates(out_dir)
    refuse_missing_step1b(args.split)
    start = time.perf_counter()
    embedder = BgeM3Embedder(config.embed_model_name(), batch_size=config.embed_batch_size())
    model = config.embed_model_name()
    with connect() as conn:
        search = make_hybrid_search(conn, embedder, model, RRF_K, DEPTH, keyword_query=first_line)
        for standard in STANDARDS:
            rows = []
            for case in split_cases(standard, args.split):
                candidates = search(case.query_text, DEPTH, standard)
                rows.append(
                    {
                        "case_id": case.case_id,
                        "standard": standard,
                        "query_text": case.query_text,
                        "gold_cre_ids": case.gold_cre_ids,
                        "candidates": [[cre_id, round(score, 6)] for cre_id, score in candidates],
                    }
                )
            path = out_dir / f"{slug_of(standard)}.jsonl"
            write_jsonl(path, rows)
            mismatches = top10_mismatches(rows, standard, args.split)
            print(f"{standard}: {len(rows)} cases, {DEPTH} candidates each -> {path}")
            print(f"  top-10 differs from the step-1b result file in {mismatches} case(s)")
            if args.split == "test":
                name = f"cache_candidates {slug_of(standard)}"
                note = f"step-1b candidates cached: {len(rows)} cases, top-10 mismatches "
                log_test_access(config.RESULTS_DIR, name, f"{note}{mismatches}", args.reason)
    meta = {
        "retriever": "step 1b: RRF(k=60, depth 50) of dense bge-m3 (full query) and "
        "full-text (title only); NIST query = title + OSCAL statement",
        "split": args.split,
        "depth": DEPTH,
        "rrf_k": RRF_K,
        "model": model,
        "seconds": round(time.perf_counter() - start, 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "mps_allocated_mb": mps_allocated_mb(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(json.dumps(meta, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
