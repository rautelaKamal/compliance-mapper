"""Cache each query's top-50 candidates from the current kept retriever (step 1b).

Run: uv run python -m scripts.cache_candidates                 # DEV (the default)
     uv run python -m scripts.cache_candidates --split test --final-test-run --reason "..."
     uv run python -m scripts.cache_candidates --model-path data/models/step6-seed1 \
         --model-name step6-seed1                              # step 6 (DEV; TEST with the
                                                               # same lock as above)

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

Step 6 (--model-path PATH --model-name NAME): the same retriever, with a fine-tuned bge-m3
loaded from a local folder for the dense side, over the rows scripts.embed_topics stored
under NAME (dense vectors and the full-text side's topic texts). Before the model is
loaded, every 'exclude:<X>' variant must exist for NAME and hold exactly the base model's
topic texts; a missing variant stops the run, it never falls back to the base rows.
Output: data/processed/candidates/<NAME>/ on DEV (or --out-dir, e.g. a scratch folder for
the TEST-run preflight), same row format. The top-10 check is skipped: the committed
step-1b result files are the base model's, so they say nothing about a fine-tuned one.
TEST (step 6 adopted on DEV on 2026-12-07; docs/TEST-RUN.md): --split test with
--model-path needs the same --final-test-run and --reason, writes to the fixed folder
data/processed/candidates/<NAME>-test/ (no --out-dir, so step 6b's verifier finds it and
the DEV files are never touched), is refused if that folder already holds candidates, and
logs each standard in results/test/test-runs.log.
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from compliance_mapper import config
from compliance_mapper.db import Connection, connect
from compliance_mapper.embed_topics import (
    refuse_reserved_model_name,
    require_local_model_dir,
    weights_sha256s,
)
from compliance_mapper.embedding import BgeM3Embedder
from compliance_mapper.eval_cases import EvalCase, build_eval_cases
from compliance_mapper.hybrid import first_line, make_hybrid_search
from compliance_mapper.memory import mps_allocated_mb, peak_rss_mb
from compliance_mapper.nist_oscal import read_statements, title_plus_statement
from compliance_mapper.records import read_sections, write_jsonl
from compliance_mapper.search import count_variant_rows
from compliance_mapper.splits import find_split, select_case_ids
from compliance_mapper.topic_text import variant_name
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
# The only fine-tuned model that may run on TEST: the adopted step 6b's seed 1 (docs/STEP6.md,
# docs/TEST-RUN.md), with the SHA-256 of its model.safetensors as trained
# (step6/runs/kaggle-v1/step6-seed-1-manifest.json). scripts/verify_candidates.py pins the
# same value for step 6b.
TEST_MODEL_WEIGHTS = {
    "step6-seed1": "9e65ee6dd72ddfd0659e36abc20f2cb7d4a3f5e45aa518f37c509c358c675529",
}
TOP10_SKIPPED = "skipped: fine-tuned model; the committed step-1b result files are the base model's"

TOPIC_TEXTS_SQL = """
SELECT cre_id, topic_text FROM topic_embeddings WHERE variant = %s AND model = %s
"""


def slug_of(standard: str) -> str:
    """File-name form of a standard name: 'NIST 800-53 v5' -> 'nist-800-53-v5'."""
    return re.sub(r"[^a-z0-9]+", "-", standard.lower()).strip("-")


def candidate_dir(part: str) -> Path:
    """Where one half's candidate files live: step1b/ for DEV, step1b-test/ for TEST."""
    return TEST_CANDIDATE_DIR if part == "test" else CANDIDATE_DIR


def fine_tuned_dir(model_name: str, out_dir: Path | None, part: str = "dev") -> Path:
    """Where a fine-tuned model's candidates go: --out-dir, else candidates/<model-name>/
    on DEV and candidates/<model-name>-test/ on TEST (never the DEV folder)."""
    if out_dir is not None:
        return out_dir
    suffix = "-test" if part == "test" else ""
    return config.PROCESSED_DIR / "candidates" / f"{slug_of(model_name)}{suffix}"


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


def refuse_existing_fine_tuned_candidates(out_dir: Path) -> None:
    """Stop before anything is loaded if a fine-tuned model's DEV folder already holds files.

    A fine-tuned run never overwrites candidate files: step 6b's DEV run is pinned to the
    SHA-256 of the files in candidates/step6-seed1/, so a re-cache goes to a new folder
    (--out-dir, e.g. the TEST-run preflight's scratch folder).
    """
    existing = [p.name for p in sorted(out_dir.glob("*.jsonl"))]
    if existing:
        raise SystemExit(
            f"STOP: candidates already cached ({', '.join(existing)} in {out_dir}); a "
            "fine-tuned run never overwrites them. Nothing was run. Use a new --out-dir."
        )


def refuse_unpinned_test_model(model_name: str, weights: dict[str, str]) -> None:
    """On TEST, stop before any TEST case is read unless this is the pinned TEST model.

    The model name must be in TEST_MODEL_WEIGHTS and the folder's model.safetensors must
    have that SHA-256, so another seed's folder can never be cached under seed 1's name.
    """
    pinned = TEST_MODEL_WEIGHTS.get(model_name)
    if pinned is None:
        raise SystemExit(
            f"{model_name} is not the model of a TEST step (only {', '.join(TEST_MODEL_WEIGHTS)})"
            "; nothing was run"
        )
    if weights.get("model.safetensors") != pinned:
        raise SystemExit(
            f"{model_name}: the folder's model.safetensors is not the pinned weights "
            f"({pinned[:12]}...); nothing was run"
        )


def topic_text_differences(texts: dict[str, str], base_texts: dict[str, str]) -> list[str]:
    """The cre_ids whose stored topic text differs between two models (or is missing in one).

    Step 6 compares two models on the same index text; an empty list means the only
    difference between the fine-tuned rows and the base rows is the vectors.
    """
    return sorted(c for c in set(texts) | set(base_texts) if texts.get(c) != base_texts.get(c))


def stored_topic_texts(conn: Connection, variant: str, model_name: str) -> dict[str, str]:
    """{cre_id: topic_text} of the rows stored for one (variant, model)."""
    rows = conn.execute(TOPIC_TEXTS_SQL, (variant, model_name)).fetchall()
    return {str(cre_id): str(text) for cre_id, text in rows}


def refuse_unready_index(conn: Connection, model_name: str, base_model: str) -> None:
    """Stop before the fine-tuned model is loaded unless its index is complete and like-for-like.

    For every standard X: the 'exclude:<X>' variant must have rows for model_name (search
    would raise later anyway, and must never fall back to another model's rows), and their
    topic texts must equal the base model's rows of the same variant, so a difference in
    the results comes from the model alone.
    """
    for standard in STANDARDS:
        variant = variant_name(standard)
        if count_variant_rows(conn, variant, model_name) == 0:
            raise SystemExit(
                f"no rows for variant {variant!r} and model {model_name!r}; embed it first "
                "(scripts.embed_topics --model-path ... --model-name ...). Nothing was run."
            )
        differ = topic_text_differences(
            stored_topic_texts(conn, variant, model_name),
            stored_topic_texts(conn, variant, base_model),
        )
        if differ:
            raise SystemExit(
                f"{variant}: the topic texts of {model_name!r} and {base_model!r} differ in "
                f"{len(differ)} topic(s) (e.g. {differ[0]}); re-embed both from the same data"
            )


def check_fine_tuned_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Stop with a clear message unless the step-6 options are used correctly.

    --model-path and --model-name go together; --out-dir only with them (the base model
    always writes step1b/) and only on DEV (TEST candidates go to their fixed folder); the
    name must not be the base model's; the folder must be a local sentence-transformers
    folder; the output must not be a step-1b folder. The TEST lock itself is checked in
    main (refuse_locked_test), as for the base model.
    """
    if args.model_path is None and args.model_name is None:
        if args.out_dir is not None:
            parser.error("--out-dir is only for a fine-tuned model (--model-path)")
        return
    if args.model_path is None or args.model_name is None:
        parser.error("--model-path and --model-name go together")
    if args.split == "test" and args.out_dir is not None:
        parser.error(
            "--out-dir is refused with --split test: TEST candidates go to "
            "data/processed/candidates/<model-name>-test/, where step 6b's verifier reads them"
        )
    try:
        refuse_reserved_model_name(args.model_name, config.embed_model_name())
        require_local_model_dir(args.model_path)
    except ValueError as exc:
        parser.error(str(exc))
    out = fine_tuned_dir(args.model_name, args.out_dir, args.split).resolve()
    if out in {CANDIDATE_DIR.resolve(), TEST_CANDIDATE_DIR.resolve()}:
        parser.error(f"{out} holds the base model's step-1b candidates; choose another folder")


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
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="step 6: local sentence-transformers folder of a fine-tuned bge-m3",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="step 6: the name scripts.embed_topics stored its rows under, e.g. step6-seed1",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="step 6, DEV only: output folder (default data/processed/candidates/"
        "<model-name>/; TEST always <model-name>-test/)",
    )
    args = parser.parse_args(argv)
    check_fine_tuned_args(parser, args)
    return args


def make_embedder(model_path: Path | None) -> BgeM3Embedder:
    """Load the base model (EMBED_MODEL), or the fine-tuned folder for step 6."""
    name_or_path = config.embed_model_name() if model_path is None else str(model_path)
    return BgeM3Embedder(name_or_path, batch_size=config.embed_batch_size())


def fine_tuned_meta(model_name: str, model_path: Path) -> dict[str, Any]:
    """meta.json fields of a step-6 run: which model and weights, and the skipped check.

    Only the folder's name is kept, not its full path; each weights file's sha256 identifies
    the weights.
    """
    return {
        "retriever": f"step 6: RRF(k=60, depth 50) of dense {model_name} (fine-tuned bge-m3, "
        "full query) and full-text (title only); NIST query = title + OSCAL statement",
        "model_dir": model_path.name,
        "weights_sha256": weights_sha256s(model_path),
        "top10_check": TOP10_SKIPPED,
    }


def main(argv: list[str] | None = None) -> int:
    """Retrieve and cache the candidates for every case of one half of NIST, ISO 27001, CWE."""
    args = parse_args(argv)
    refuse_locked_test(args.split, args.final_test_run, args.reason)
    fine_tuned = args.model_path is not None
    if fine_tuned:
        out_dir = fine_tuned_dir(args.model_name, args.out_dir, args.split)
        extra_meta = fine_tuned_meta(args.model_name, args.model_path)
    else:
        out_dir = candidate_dir(args.split)
        extra_meta = {}
    if args.split == "test":
        refuse_existing_test_candidates(out_dir)
        if fine_tuned:
            refuse_unpinned_test_model(args.model_name, extra_meta["weights_sha256"])
    elif fine_tuned:
        refuse_existing_fine_tuned_candidates(out_dir)
    if not fine_tuned:
        refuse_missing_step1b(args.split)
    start = time.perf_counter()
    model = args.model_name if fine_tuned else config.embed_model_name()
    with connect() as conn:
        if fine_tuned:
            refuse_unready_index(conn, model, config.embed_model_name())
        embedder = make_embedder(args.model_path)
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
            print(f"{standard}: {len(rows)} cases, {DEPTH} candidates each -> {path}")
            if fine_tuned:
                print(f"  top-10 check {TOP10_SKIPPED}")
                if args.split == "test":
                    name = f"cache_candidates {slug_of(model)} {slug_of(standard)}"
                    note = f"step-6 candidates cached ({model}): {len(rows)} cases"
                    log_test_access(config.RESULTS_DIR, name, note, args.reason)
                continue
            mismatches = top10_mismatches(rows, standard, args.split)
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
    } | extra_meta
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(json.dumps(meta, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
