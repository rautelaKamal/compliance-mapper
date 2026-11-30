"""Step 3b: final order = RRF (k=60) of the step-1b rank and the reranker rank (no model).

Run: uv run python -m scripts.fuse_rerank

Reads, for every DEV case, the step-1b candidate order (data/processed/candidates/step1b/)
and the reranker's score for each of those 50 candidates (data/processed/rerank_scores/
step3-top50/, saved by `scripts.rerank_candidates --scores-only`, which must have
reproduced the saved step-3 top 10). For each case:
    retriever ranking = the step-1b order; reranker ranking = candidates by score;
    fused = RRF (k=60) of the two rankings over the same 50 candidates; top 10 scored.
Writes one result file per standard and a dev-trials.log line each.
"""

import json

from compliance_mapper import config
from compliance_mapper.eval_cases import EvalCase
from compliance_mapper.records import read_jsonl
from compliance_mapper.rerank import RERANKER_MODEL, RERANKER_REVISION, reranker_ranking
from compliance_mapper.rrf import rrf_fuse
from compliance_mapper.runner import run_eval, write_result
from scripts.cache_candidates import CANDIDATE_DIR, STANDARDS, slug_of
from scripts.rerank_candidates import lookup_search, scores_dir, split_info
from scripts.run_eval import K_MAX, log_dev_trial

TOP_N = 50
RRF_K = 60


def main() -> int:
    """Fuse the two rankings for every DEV case and write the step-3b result files."""
    meta_path = scores_dir(TOP_N) / "meta.json"
    if not meta_path.exists():
        raise SystemExit(f"no saved reranker scores at {meta_path}; run rerank --scores-only")
    if not json.loads(meta_path.read_text())["verified_against_step3"]:
        raise SystemExit("saved reranker scores were not verified against step 3; not fusing")
    results = []
    for standard in STANDARDS:
        candidates = {
            r["case_id"]: r for r in read_jsonl(CANDIDATE_DIR / f"{slug_of(standard)}.jsonl")
        }
        scored = {
            r["case_id"]: r["scores"]
            for r in read_jsonl(scores_dir(TOP_N) / f"{slug_of(standard)}.jsonl")
        }
        by_query = {}
        for case_id, row in candidates.items():
            retriever_ids = [c for c, _ in row["candidates"][:TOP_N]]
            rerank_ids = reranker_ranking([(c, float(s)) for c, s in scored[case_id]])
            if sorted(retriever_ids) != sorted(rerank_ids):
                raise SystemExit(f"{case_id}: reranker scores do not cover the same candidates")
            by_query[row["query_text"]] = rrf_fuse([retriever_ids, rerank_ids], TOP_N, RRF_K)
        cases = [
            EvalCase(cid, standard, cid.split(":", 1)[1], r["query_text"], r["gold_cre_ids"])
            for cid, r in candidates.items()
        ]
        name = f"w2_dev_s3b_rrf-1b-rerank_{slug_of(standard)}"
        run_config = {
            "search": "db",
            "model": config.embed_model_name(),
            "query_text": "title+statement" if standard == "NIST 800-53 v5" else "section",
            "split": split_info(standard),
            "method": "hybrid+rerank-rrf",
            "retriever": "step 1b (RRF k=60, depth 50, full-text on title only)",
            "reranker": RERANKER_MODEL,
            "reranker_revision": RERANKER_REVISION,
            "rerank_top_n": TOP_N,
            "fusion": f"RRF k={RRF_K} of step-1b rank and reranker rank",
        }
        results.append(
            (name, run_eval(cases, lookup_search(by_query), standard, K_MAX, name, run_config))
        )
    for name, result in results:
        write_result(result, config.RESULTS_DIR / f"{name}.json")
        log_dev_trial(config.RESULTS_DIR, result)
        print(
            f"{name}: recall@5 {result['metrics']['recall@5']:.4f} "
            f"CI {result['metrics_ci']['recall@5']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
