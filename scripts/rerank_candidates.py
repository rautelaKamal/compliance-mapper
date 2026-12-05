"""Step 3: re-rank the cached step-1b candidates with BAAI/bge-reranker-base, on DEV.

Run: uv run python -m scripts.rerank_candidates [--top-n 50]

Order of work (owner's rules for step 3):
1. Memory gate BEFORE loading the reranker: print free memory and swap; if swap used is
   above 8 GB, stop without loading anything.
2. bge-m3 is not loaded here at all: the candidates come from disk
   (data/processed/candidates/step1b/, written by scripts.cache_candidates in another
   process), so the two models are never in memory together.
3. For each DEV case, score (query, topic text) for the top-N candidates, re-order them,
   and write a normal result file per standard (metrics + CIs) plus a dev-trials.log line.
4. Report time per query, peak memory and how many queries / topic texts were cut.
"""

import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from compliance_mapper import config
from compliance_mapper.contracts import SearchFn
from compliance_mapper.eval_cases import EvalCase
from compliance_mapper.memory import mps_allocated_mb, peak_rss_mb, system_memory_mb
from compliance_mapper.records import read_jsonl, read_sections, read_topics, write_jsonl
from compliance_mapper.rerank import (
    MAX_LENGTH,
    QUERY_MAX_TOKENS,
    RERANKER_MODEL,
    RERANKER_REVISION,
    PairCut,
    rerank_order,
)
from compliance_mapper.runner import run_eval, write_result
from compliance_mapper.splits import file_sha256, find_split
from compliance_mapper.topic_text import build_topic_text, sections_by_topic
from scripts.cache_candidates import CANDIDATE_DIR, STANDARDS, slug_of
from scripts.run_eval import K_MAX, log_dev_trial

SWAP_LIMIT_MB = 8 * 1024


def memory_gate() -> dict[str, float] | None:
    """Print free memory and swap; exit (status 2) if swap used is above 8 GB."""
    mem = system_memory_mb()
    if mem is None:
        print("memory gate: not on macOS, cannot read swap; continuing")
        return None
    print(
        f"memory gate: free {mem['free']:.0f} MB, inactive (reclaimable) "
        f"{mem['inactive']:.0f} MB, swap used {mem['swap_used']:.0f} MB "
        f"(limit {SWAP_LIMIT_MB} MB)"
    )
    if mem["swap_used"] > SWAP_LIMIT_MB:
        raise SystemExit(
            f"STOP: swap used {mem['swap_used']:.0f} MB > {SWAP_LIMIT_MB} MB; the reranker "
            "was NOT loaded. Free memory (close other apps) and re-run."
        )
    return mem


def check_deadline(stop_at: str | None) -> None:
    """Exit cleanly, before writing anything, once the local clock reaches stop_at (HH:MM).

    Lets a run respect an outside time limit (e.g. the 13:30 IST no-heavy-runs window).
    """
    if stop_at is not None and datetime.now().strftime("%H:%M") >= stop_at:
        raise SystemExit(f"STOP: reached --stop-at {stop_at}; no results were written")


def topic_texts_for(standard: str) -> dict[str, str]:
    """Every topic's index text with `standard` held out (the same text the retriever saw)."""
    topics = read_topics(config.TOPICS_JSONL)
    grouped = sections_by_topic(read_sections(config.SECTIONS_JSONL))
    return {t.cre_id: build_topic_text(t, grouped.get(t.cre_id, []), standard) for t in topics}


def lookup_search(by_query: dict[str, list[tuple[str, float]]]) -> SearchFn:
    """A search function that returns the precomputed re-ranked list for each query.

    The runner then scores it exactly like any other search, so the result file has the
    same shape, metrics and CIs as every other run.
    """

    def search(query_text: str, k: int, exclude_standard: str) -> list[tuple[str, float]]:
        """Return the top k of the re-ranked list for this query."""
        return by_query[query_text][:k]

    return search


def scores_dir(top_n: int) -> Path:
    """Where the full reranker scores (every candidate, not only the top 10) are saved."""
    return config.PROCESSED_DIR / "rerank_scores" / f"step3-top{top_n}"


def save_scores(all_scores: dict[str, list[dict[str, Any]]], top_n: int, verified: bool) -> None:
    """Save each query's reranker score for every scored candidate, per standard.

    verified=True records that this run reproduced the saved step-3 top 10 exactly, so the
    scores are the ones step 3 used (the step-3b fusion refuses unverified scores).
    """
    out = scores_dir(top_n)
    for standard, rows in all_scores.items():
        write_jsonl(out / f"{slug_of(standard)}.jsonl", rows)
    meta = {
        "reranker": f"{RERANKER_MODEL}@{RERANKER_REVISION}",
        "top_n": top_n,
        "verified_against_step3": verified,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"saved all reranker scores to {out} (verified: {verified})")


def top10_mismatches(name: str, result: dict[str, Any]) -> int:
    """Cases whose top 10 differs from an existing saved result file of the same name.

    Returns 0 when there is no saved file yet (nothing to compare with).
    """
    path = config.RESULTS_DIR / f"{name}.json"
    if not path.exists():
        return 0
    saved = {
        c["case_id"]: [r[0] for r in c["retrieved"]] for c in json.loads(path.read_text())["cases"]
    }
    return sum(1 for c in result["cases"] if [r[0] for r in c["retrieved"]] != saved[c["case_id"]])


def split_info(standard: str, part: str = "dev") -> dict[str, Any]:
    """Describe the split half used ("dev" or "test"), in the same form as run_eval records it."""
    path, split = find_split(config.REPO_ROOT / "splits", standard)
    return {
        "part": part,
        "file": str(path.relative_to(config.REPO_ROOT)),
        "sha256": file_sha256(path),
        "status": split.status,
    }


def main() -> int:
    """Gate, load the reranker, re-rank every standard's DEV candidates, write results."""
    parser = argparse.ArgumentParser(description="Re-rank cached candidates (step 3)")
    parser.add_argument("--top-n", type=int, default=50, help="candidates re-ranked per query")
    parser.add_argument(
        "--stop-at",
        default=None,
        help="local time HH:MM; stop cleanly (writing nothing) if reached, e.g. 13:25",
    )
    parser.add_argument(
        "--scores-only",
        action="store_true",
        help="re-run only to save all top-N scores; must reproduce the saved step-3 top 10; "
        "writes no result files and no dev-trials.log lines",
    )
    args = parser.parse_args()

    gate = memory_gate()
    from compliance_mapper.rerank import BgeReranker  # imported only after the gate

    load_start = time.perf_counter()
    reranker = BgeReranker(batch_size=config.embed_batch_size())
    load_seconds = time.perf_counter() - load_start

    per_query_seconds: list[float] = []
    cuts: list[PairCut] = []
    cut_texts: set[tuple[str, str]] = set()
    scored_texts: set[tuple[str, str]] = set()
    cut_queries: set[str] = set()
    run_names = []
    finished: list[tuple[str, dict[str, Any]]] = []
    all_scores: dict[str, list[dict[str, Any]]] = {}
    for standard in STANDARDS:
        rows = read_jsonl(CANDIDATE_DIR / f"{slug_of(standard)}.jsonl")
        texts = topic_texts_for(standard)
        reranked: dict[str, list[tuple[str, float]]] = {}
        for row in rows:
            check_deadline(args.stop_at)
            candidates = [(c, float(s)) for c, s in row["candidates"]]
            head = candidates[: args.top_n]
            started = time.perf_counter()
            scores, pair_cuts = reranker.score(row["query_text"], [texts[c] for c, _ in head])
            per_query_seconds.append(time.perf_counter() - started)
            for (cre_id, _), cut in zip(head, pair_cuts, strict=True):
                scored_texts.add((standard, cre_id))
                if cut.topic_cut:
                    cut_texts.add((standard, cre_id))
                if cut.query_cut:
                    cut_queries.add(row["case_id"])
            cuts.extend(pair_cuts)
            reranked[row["case_id"]] = rerank_order(candidates, scores, args.top_n)
            all_scores.setdefault(standard, []).append(
                {
                    "case_id": row["case_id"],
                    "scores": [[c, round(x, 6)] for (c, _), x in zip(head, scores, strict=True)],
                }
            )

        cases = [
            EvalCase(
                r["case_id"],
                standard,
                r["case_id"].split(":", 1)[1],
                r["query_text"],
                r["gold_cre_ids"],
            )
            for r in rows
        ]
        by_query = {r["query_text"]: reranked[r["case_id"]] for r in rows}
        if len(by_query) != len(rows):
            raise SystemExit(f"{standard}: two DEV cases share a query text; cannot map results")

        search = lookup_search(by_query)
        name = f"w2_dev_s3_rerank-base-top{args.top_n}_{slug_of(standard)}"
        run_config = {
            "search": "db",
            "model": config.embed_model_name(),
            "query_text": "title+statement" if standard == "NIST 800-53 v5" else "section",
            "split": split_info(standard),
            "method": "hybrid+rerank",
            "retriever": "step 1b (RRF k=60, depth 50, full-text on title only)",
            "reranker": RERANKER_MODEL,
            "reranker_revision": RERANKER_REVISION,
            "rerank_top_n": args.top_n,
            "max_length": MAX_LENGTH,
            "query_max_tokens": QUERY_MAX_TOKENS,
        }
        finished.append((name, run_eval(cases, search, standard, K_MAX, name, run_config)))

    # Written only now, after every standard is done: a run stopped by --stop-at leaves no
    # partial result files and no dev-trials.log lines.
    mismatches = {name: top10_mismatches(name, result) for name, result in finished}
    print(f"top 10 vs the saved step-3 result files, cases that differ: {mismatches}")
    print(
        f"cost: model load {load_seconds:.1f} s, {len(per_query_seconds)} queries, "
        f"mean {statistics.mean(per_query_seconds):.2f} s/query "
        f"(max {max(per_query_seconds):.2f}), peak RSS {peak_rss_mb():.0f} MB, "
        f"MPS {mps_allocated_mb()} MB"
    )
    if args.scores_only:
        if any(mismatches.values()):
            raise SystemExit("STOP: the re-run does not reproduce step 3; scores NOT saved")
        save_scores(all_scores, args.top_n, verified=True)
        return 0
    save_scores(all_scores, args.top_n, verified=False)
    for name, result in finished:
        write_result(result, config.RESULTS_DIR / f"{name}.json")
        log_dev_trial(config.RESULTS_DIR, result)
        run_names.append(name)
        print(
            f"{name}: recall@5 {result['metrics']['recall@5']:.4f} "
            f"CI {result['metrics_ci']['recall@5']} -> results/{name}.json"
        )

    report = {
        "reranker": f"{RERANKER_MODEL}@{RERANKER_REVISION}",
        "device": reranker.device,
        "top_n": args.top_n,
        "memory_before_load_mb": gate,
        "model_load_seconds": round(load_seconds, 1),
        "queries": len(per_query_seconds),
        "pairs_scored": len(cuts),
        "seconds_per_query_mean": round(statistics.mean(per_query_seconds), 3),
        "seconds_per_query_median": round(statistics.median(per_query_seconds), 3),
        "seconds_per_query_max": round(max(per_query_seconds), 3),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "mps_allocated_mb": mps_allocated_mb(),
        "truncation": {
            "max_length": MAX_LENGTH,
            "query_max_tokens": QUERY_MAX_TOKENS,
            "queries_cut": len(cut_queries),
            "pairs_with_topic_cut": sum(1 for c in cuts if c.topic_cut),
            "distinct_topic_texts_scored": len(scored_texts),
            "distinct_topic_texts_cut": len(cut_texts),
        },
        "runs": run_names,
    }
    out = config.RESULTS_DIR / f"rerank_report_top{args.top_n}.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
