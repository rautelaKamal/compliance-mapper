"""Cache each DEV query's top-50 candidates from the current kept retriever (step 1b).

Run: uv run python -m scripts.cache_candidates

Retriever (docs/ABLATION.md, step 1b): RRF (k=60, depth 50) of dense bge-m3 on the full
query and Postgres full-text on the title only; NIST query = title + OSCAL statement.
Writes data/processed/candidates/step1b/<standard>.jsonl, one line per DEV case:
{case_id, standard, query_text, gold_cre_ids, candidates: [[cre_id, rrf_score], ...]}.

This runs in its own process and loads only bge-m3; the reranker runs in a separate
process afterwards (scripts.rerank_candidates), so the two models are never in memory
together. As a consistency check, the cached top 10 must equal the step-1b result files.
"""

import json
import re
import time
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

NIST = "NIST 800-53 v5"
STANDARDS = [NIST, "ISO 27001", "CWE"]
DEPTH = 50
RRF_K = 60
CANDIDATE_DIR = config.PROCESSED_DIR / "candidates" / "step1b"
STEP1B_RESULTS = {
    NIST: "w2_dev_s1b_hybrid-rrf60-fts-title_nist",
    "ISO 27001": "w2_dev_s1b_hybrid-rrf60-fts-title_iso-27001",
    "CWE": "w2_dev_s1b_hybrid-rrf60-fts-title_cwe",
}


def slug_of(standard: str) -> str:
    """File-name form of a standard name: 'NIST 800-53 v5' -> 'nist-800-53-v5'."""
    return re.sub(r"[^a-z0-9]+", "-", standard.lower()).strip("-")


def dev_cases(standard: str) -> list[EvalCase]:
    """The DEV cases of one standard, with the official query text (EVAL-RULES section 2)."""
    cases = build_eval_cases(read_sections(config.SECTIONS_JSONL), standard)
    _, split = find_split(config.REPO_ROOT / "splits", standard)
    keep = select_case_ids(split, "dev")
    cases = [c for c in cases if c.case_id in keep]
    if standard == NIST:
        statements = read_statements(config.PROCESSED_DIR / "nist_statements.jsonl")
        cases = [title_plus_statement(c, statements) for c in cases]
    return cases


def top10_mismatches(rows: list[dict[str, Any]], standard: str) -> int:
    """Count cases whose cached top 10 differs from the step-1b result file."""
    path = config.RESULTS_DIR / f"{STEP1B_RESULTS[standard]}.json"
    stored = {
        c["case_id"]: [r[0] for r in c["retrieved"]] for c in json.loads(path.read_text())["cases"]
    }
    return sum(1 for r in rows if [c[0] for c in r["candidates"][:10]] != stored[r["case_id"]])


def main() -> int:
    """Retrieve and cache the candidates for every DEV case of NIST, ISO 27001 and CWE."""
    start = time.perf_counter()
    embedder = BgeM3Embedder(config.embed_model_name(), batch_size=config.embed_batch_size())
    model = config.embed_model_name()
    with connect() as conn:
        search = make_hybrid_search(conn, embedder, model, RRF_K, DEPTH, keyword_query=first_line)
        for standard in STANDARDS:
            rows = []
            for case in dev_cases(standard):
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
            path = CANDIDATE_DIR / f"{slug_of(standard)}.jsonl"
            write_jsonl(path, rows)
            mismatches = top10_mismatches(rows, standard)
            print(f"{standard}: {len(rows)} cases, {DEPTH} candidates each -> {path}")
            print(f"  top-10 differs from the step-1b result file in {mismatches} case(s)")
    meta = {
        "retriever": "step 1b: RRF(k=60, depth 50) of dense bge-m3 (full query) and "
        "full-text (title only); NIST query = title + OSCAL statement",
        "depth": DEPTH,
        "rrf_k": RRF_K,
        "model": model,
        "seconds": round(time.perf_counter() - start, 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "mps_allocated_mb": mps_allocated_mb(),
    }
    (CANDIDATE_DIR / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(json.dumps(meta, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
