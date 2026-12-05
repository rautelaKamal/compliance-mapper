"""Step 6: compare fine-tuned bge-m3 seeds with base step 1b on DEV, and apply the gate.

Run: uv run python -m scripts.compare_step6

No model, no database, no TEST case. It reads:
- base step 1b's cached DEV candidates, data/processed/candidates/step1b/
  (scripts.cache_candidates);
- each fine-tuned seed n = 1, 2, 3 whose folder exists, data/processed/candidates/
  step6-seed<n>/ (scripts.cache_candidates --model-path ... --model-name step6-seed<n>);
  missing seeds are named in the report;
- data/processed/topics.jsonl, for the topic tree of the secondary metric;
- splits/*.json, only to check that every case id is in a DEV half (anything else stops).
It writes docs/STEP6-RESULTS.md and prints the gate line.

Per set (NIST dev, ISO 27001 dev, CWE dev, pool DEV = ISO + CWE, combined DEV = all
three): recall@5/10/20/50 and MRR (cut at rank 10, as in every result file), each with
its 95% percentile-bootstrap CI (compliance_mapper.bootstrap: 1,000 resamples, seed
20261129); each seed vs base: paired bootstrap of the per-case differences (B - A), cases
matched by case id, with the improvement-rule verdict. Secondary (owner, 2026-12-05;
never decides anything): hierarchy-aware recall@5 (metrics.hierarchy_recall_at_k).

Gate (owner, 2026-12-05), seed 1 only: if the paired 95% CI of combined-DEV recall@10,
seed 1 minus base step 1b, is entirely above zero, run step 6b (the step-5 verifier on
seed 1's candidates); otherwise step 6 is not adopted. Seeds 2 and 3 show the spread only.
"""

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from compliance_mapper import config
from compliance_mapper.bootstrap import BOOTSTRAP_SEED, N_RESAMPLES, bootstrap_ci, verdict
from compliance_mapper.metrics import (
    direct_neighbours,
    hierarchy_recall_at_k,
    recall_at_k,
    reciprocal_rank,
)
from compliance_mapper.records import read_jsonl, read_topics
from compliance_mapper.splits import find_split, select_case_ids
from scripts.cache_candidates import CANDIDATE_DIR, DEPTH, RRF_K, STANDARDS, slug_of

Row = dict[str, Any]
Run = dict[str, list[Row]]  # standard -> its cached rows
Scores = dict[str, dict[str, dict[str, float]]]  # set -> metric -> case_id -> value
Stat = tuple[float, float, float]  # mean (or mean difference), CI low, CI high

SEEDS = (1, 2, 3)
GATE_SEED = 1
BASE = "base step 1b"
RECALL_KS = (5, 10, 20, 50)
MRR_CUT = 10
METRICS = (*(f"recall@{k}" for k in RECALL_KS), "mrr")
HIERARCHY = "hierarchy recall@5"
CEILING = ("recall@10", "recall@20", "recall@50")
COMBINED = "combined DEV"
GATE_METRIC = "recall@10"
SET_ORDER = ("combined DEV", "NIST dev", "pool DEV (ISO+CWE)", "ISO 27001 dev", "CWE dev")
GATE_PASSED = "gate passed: run step 6b (the step-5 verifier on seed 1's candidates)"
GATE_FAILED = "gate not passed: step 6 is not adopted"
REPORT_PATH = config.DOCS_DIR / "STEP6-RESULTS.md"


def seed_name(seed: int) -> str:
    """The model name (and candidate folder name) of one seed: 1 -> 'step6-seed1'."""
    return f"step6-seed{seed}"


def read_run(folder: Path) -> Run:
    """Read one model's cached DEV candidates: {standard: rows}, one file per standard.

    A missing file stops the script: a partial run must not be scored as if it were whole.
    """
    run: Run = {}
    for standard in STANDARDS:
        path = folder / f"{slug_of(standard)}.jsonl"
        if not path.exists():
            raise SystemExit(f"{path} is missing: cache every standard first")
        run[standard] = read_jsonl(path)
    return run


def read_meta(folder: Path) -> dict[str, Any]:
    """Read a candidate folder's meta.json (written last by scripts.cache_candidates).

    Without it the run did not finish, so its files are not used.
    """
    path = folder / "meta.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: the caching run did not finish")
    meta: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return meta


def dev_case_ids(splits_dir: Path) -> set[str]:
    """Every DEV case id of the three standards, from the committed split files (ids only)."""
    ids: set[str] = set()
    for standard in STANDARDS:
        _, split = find_split(splits_dir, standard)
        ids |= {c for c in select_case_ids(split, "dev") if c.startswith(f"{standard}:")}
    return ids


def check_rows(run: Run, dev_ids: set[str], label: str) -> None:
    """Stop unless every row is a DEV case of its own standard, once, with 50 candidates.

    The DEV check is what keeps a TEST number out of the report: a row outside the DEV
    halves stops the script. A shorter list would silently lower recall@50.
    """
    for standard, rows in run.items():
        ids = [r["case_id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise SystemExit(f"{label} {standard}: a case id appears twice")
        for row in rows:
            if row["case_id"] not in dev_ids or row["standard"] != standard:
                raise SystemExit(f"{label} {standard}: a row is not a DEV case of {standard}")
            if len(row["candidates"]) < DEPTH:
                raise SystemExit(f"{label} {standard}: a row has fewer than {DEPTH} candidates")


def check_paired(base: Run, seed: Run, label: str) -> None:
    """Stop unless a seed has exactly the base's cases, with the same gold topics.

    Paired differences need the same cases on both sides; the gold must match too, or
    the two files were not built from the same data.
    """
    for standard in STANDARDS:
        base_gold = {r["case_id"]: r["gold_cre_ids"] for r in base[standard]}
        seed_gold = {r["case_id"]: r["gold_cre_ids"] for r in seed[standard]}
        if base_gold != seed_gold:
            raise SystemExit(f"{label} {standard}: cases or gold topics differ from {BASE}")


def check_seed_meta(meta: dict[str, Any], base_meta: dict[str, Any], name: str) -> None:
    """Stop unless a seed's folder was cached by its own model, on DEV, with base's settings."""
    if meta.get("model") != name or meta.get("split") != "dev":
        raise SystemExit(
            f"{name}: meta.json says model {meta.get('model')!r}, split "
            f"{meta.get('split')!r}; expected {name!r} on dev"
        )
    for key in ("depth", "rrf_k"):
        if meta.get(key) != base_meta.get(key):
            raise SystemExit(f"{name}: {key} {meta.get(key)} differs from {BASE}'s")


def build_sets(run: Run) -> dict[str, list[Row]]:
    """The five DEV sets of one run: each standard, the ISO + CWE pool, and combined."""
    nist, iso, cwe = (run[s] for s in STANDARDS)
    return {
        "NIST dev": nist,
        "ISO 27001 dev": iso,
        "CWE dev": cwe,
        "pool DEV (ISO+CWE)": iso + cwe,
        "combined DEV": nist + iso + cwe,
    }


def case_metrics(
    retrieved: Sequence[str], gold: Sequence[str], neighbours: dict[str, set[str]]
) -> dict[str, float]:
    """Every metric of one case, from its ranked candidate ids and its gold topics."""
    values = {f"recall@{k}": recall_at_k(retrieved, gold, k) for k in RECALL_KS}
    values["mrr"] = reciprocal_rank(retrieved, gold, MRR_CUT)
    values[HIERARCHY] = hierarchy_recall_at_k(retrieved, gold, 5, neighbours)
    return values


def score_sets(run: Run, neighbours: dict[str, set[str]]) -> Scores:
    """{set: {metric: {case_id: value}}} for one run, using the cached candidate order."""
    scores: Scores = {}
    for set_name, rows in build_sets(run).items():
        by_metric: dict[str, dict[str, float]] = {m: {} for m in (*METRICS, HIERARCHY)}
        for row in rows:
            retrieved = [cre_id for cre_id, _score in row["candidates"]]
            for metric, value in case_metrics(retrieved, row["gold_cre_ids"], neighbours).items():
                by_metric[metric][row["case_id"]] = value
        scores[set_name] = by_metric
    return scores


def mean_ci(by_case: dict[str, float]) -> Stat:
    """Mean over cases and its 95% bootstrap CI; cases in case-id order, as pool_results does.

    The order matters for a fixed-seed bootstrap; case-id order makes base step 1b's
    recall@5/10 and MRR intervals the same as in its result files and the ablation table.
    """
    values = [by_case[case_id] for case_id in sorted(by_case)]
    low, high = bootstrap_ci(values)
    return sum(values) / len(values), low, high


def paired_diff(a: dict[str, float], b: dict[str, float]) -> Stat:
    """Mean per-case difference (B - A) and its paired 95% CI, matched by case id."""
    if set(a) != set(b):
        raise ValueError("paired comparison needs the same cases in both runs")
    diffs = [b[case_id] - a[case_id] for case_id in sorted(a)]
    low, high = bootstrap_ci(diffs)
    return sum(diffs) / len(diffs), low, high


def fmt_value(stat: Stat) -> str:
    """'0.4567 [0.400, 0.510]': a mean with its CI, as in docs/ABLATION.md."""
    return f"{stat[0]:.4f} [{stat[1]:.3f}, {stat[2]:.3f}]"


def fmt_diff(stat: Stat) -> str:
    """'+0.0123 [-0.010, +0.035]': a signed difference with its paired CI."""
    return f"{stat[0]:+.4f} [{stat[1]:+.3f}, {stat[2]:+.3f}]"


def gate_text(seed_scores: dict[str, Scores], base_scores: Scores) -> str:
    """The gate line: seed 1's combined-DEV recall@10 vs base step 1b, by the improvement rule.

    Only seed 1 decides; without seed 1 the gate is not computed.
    """
    name = seed_name(GATE_SEED)
    if name not in seed_scores:
        return f"gate not computed: {name}'s candidates are missing"
    stat = paired_diff(base_scores[COMBINED][GATE_METRIC], seed_scores[name][COMBINED][GATE_METRIC])
    decision = GATE_PASSED if verdict(stat[1], stat[2]) == "improvement" else GATE_FAILED
    n = len(base_scores[COMBINED][GATE_METRIC])
    return (
        f"{decision}. Combined-DEV {GATE_METRIC}, {name} - {BASE}: {fmt_diff(stat)} "
        f"(paired 95% CI, n={n})"
    )


def spread_text(seed_scores: dict[str, Scores], base_scores: Scores) -> str:
    """The same difference for seeds 2 and 3: spread only, never the gate."""
    parts = []
    for seed in SEEDS:
        name = seed_name(seed)
        if seed == GATE_SEED:
            continue
        if name not in seed_scores:
            parts.append(f"{name}: missing")
            continue
        stat = paired_diff(
            base_scores[COMBINED][GATE_METRIC], seed_scores[name][COMBINED][GATE_METRIC]
        )
        parts.append(f"{name}: {fmt_diff(stat)}")
    return "; ".join(parts)


def value_table(metrics: Sequence[str], set_name: str, runs: dict[str, Scores]) -> list[str]:
    """Markdown rows: one per metric, one column per run (base first), value [CI]."""
    lines = [
        "| metric | " + " | ".join(runs) + " |",
        "|---|" + "---|" * len(runs),
    ]
    for metric in metrics:
        cells = [fmt_value(mean_ci(scores[set_name][metric])) for scores in runs.values()]
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    return lines


def diff_table(
    metrics: Sequence[str], set_name: str, base: Scores, seeds: dict[str, Scores]
) -> list[str]:
    """Markdown rows: one per (metric, seed), with B - A, its paired CI and the verdict."""
    lines = [
        "| metric | B (A = base step 1b) | B - A [paired 95% CI] | verdict |",
        "|---|---|---|---|",
    ]
    for metric in metrics:
        for name, scores in seeds.items():
            stat = paired_diff(base[set_name][metric], scores[set_name][metric])
            lines.append(f"| {metric} | {name} | {fmt_diff(stat)} | {verdict(stat[1], stat[2])} |")
    return lines


def secondary_tables(base: Scores, seeds: dict[str, Scores]) -> list[str]:
    """The hierarchy-aware recall@5 tables: values per set, then differences per set."""
    runs = {BASE: base, **seeds}
    lines = ["| set | " + " | ".join(runs) + " |", "|---|" + "---|" * len(runs)]
    for set_name in SET_ORDER:
        cells = [fmt_value(mean_ci(scores[set_name][HIERARCHY])) for scores in runs.values()]
        lines.append(f"| {set_name} | " + " | ".join(cells) + " |")
    lines += ["", "| set | B (A = base step 1b) | B - A [paired 95% CI] | verdict |"]
    lines.append("|---|---|---|---|")
    for set_name in SET_ORDER:
        for name, scores in seeds.items():
            stat = paired_diff(base[set_name][HIERARCHY], scores[set_name][HIERARCHY])
            lines.append(
                f"| {set_name} | {name} | {fmt_diff(stat)} | {verdict(stat[1], stat[2])} |"
            )
    return lines


def ceiling_table(base: Scores) -> list[str]:
    """Base step 1b's recall@10/20/50 per set: what a re-ranker of its top N could reach."""
    lines = ["| set | " + " | ".join(CEILING) + " |", "|---|" + "---|" * len(CEILING)]
    for set_name in SET_ORDER:
        cells = [fmt_value(mean_ci(base[set_name][m])) for m in CEILING]
        lines.append(f"| {set_name} | " + " | ".join(cells) + " |")
    return lines


def weights_text(meta: dict[str, Any]) -> str:
    """'model.safetensors sha256 1a2b3c4d5e6f...': each weights file with its hash's start.

    The full hashes are in the seed's meta.json; 12 hex digits are enough to match a
    model with the hash recorded when it was trained (docs/STEP6.md, run log).
    """
    hashes: dict[str, str] = meta.get("weights_sha256") or {}
    if not hashes:
        return "weights sha256 not recorded"
    return ", ".join(f"{name} sha256 {sha[:12]}..." for name, sha in sorted(hashes.items()))


def seeds_text(seed_meta: dict[str, dict[str, Any]]) -> str:
    """Which seeds are present (with their weights' hashes) and which are missing."""
    present = [f"{name} ({weights_text(meta)})" for name, meta in seed_meta.items()]
    missing = [seed_name(s) for s in SEEDS if seed_name(s) not in seed_meta]
    return (
        f"Seeds present: {', '.join(present)}. "
        f"Missing: {', '.join(missing) if missing else 'none'}."
    )


def build_report(
    base: Scores, seeds: dict[str, Scores], base_meta: dict[str, Any], seed_meta: dict[str, Any]
) -> str:
    """The whole docs/STEP6-RESULTS.md text: gate first, then per-set tables, then the rest."""
    lines = [
        "# Step 6 results: fine-tuned bge-m3 vs base step 1b (DEV only)",
        "",
        "_Generated by `uv run python -m scripts.compare_step6` from the cached DEV candidates "
        "in `data/processed/candidates/`; do not edit by hand. Rules: `docs/EVAL-RULES.md` §6._",
        "",
        f"**Gate (seed 1 only): {gate_text(seeds, base)}.**",
        "",
        f"Spread (seeds 2 and 3, never the gate): {spread_text(seeds, base)}.",
        "",
        seeds_text(seed_meta),
        "",
        f"A = {BASE}: RRF (k={RRF_K}, depth {DEPTH} per list) of dense "
        f"`{base_meta.get('model')}` on the full query and Postgres full-text on the title "
        "only; NIST query = title + OSCAL statement. B = a fine-tuned seed in the same "
        "retriever, over its own copy of the same held-out topic texts (`exclude:<X>`). "
        "Every number is DEV; the script stops on any case id outside the DEV halves, so no "
        "TEST number can appear. Values: mean [95% percentile bootstrap CI over cases, "
        f"{N_RESAMPLES:,} resamples, seed {BOOTSTRAP_SEED}]. Differences: paired bootstrap of "
        "the per-case (B - A), cases matched by case id. Verdict = the improvement rule: CI "
        "entirely above zero = improvement, entirely below = worse, otherwise no clear "
        f"difference. MRR is cut at rank {MRR_CUT}, as in every result file. Combined DEV = "
        "NIST dev + ISO 27001 dev + CWE dev (the decision set); pool DEV = ISO 27001 dev + "
        "CWE dev.",
    ]
    runs = {BASE: base, **seeds}
    for set_name in SET_ORDER:
        n = len(base[set_name]["recall@5"])
        lines += ["", f"## {set_name} (n={n})", ""]
        lines += value_table(METRICS, set_name, runs)
        lines.append("")
        lines += diff_table(METRICS, set_name, base, seeds)
    lines += [
        "",
        "## Secondary: hierarchy-aware recall@5 (never decides anything)",
        "",
        "Declared by the owner on 2026-12-05 as a secondary metric; strict recall@5 stays "
        "the primary one. A gold topic counts as found if it, or one of its DIRECT parents "
        "or children in OpenCRE's topic tree (`parent_cre_ids` in `topics.jsonl`; children = "
        "topics listing it as a parent), is in the top 5; per case = found gold / all gold; "
        "averaged over cases (`compliance_mapper.metrics.hierarchy_recall_at_k`).",
        "",
    ]
    lines += secondary_tables(base, seeds)
    lines += [
        "",
        f"## {BASE} ceiling: recall@10, @20, @50",
        "",
        "The share of gold topics anywhere in the base retriever's top 10, 20 or 50. The "
        "verifier (steps 4-5) only re-orders the top 10, so recall@10 bounds what it can "
        "reach.",
        "",
    ]
    lines += ceiling_table(base)
    return "\n".join(lines) + "\n"


# The per-standard sets each logged as one DEV trial (EVAL-RULES section 8).
TRIAL_SETS = {"NIST dev": "nist-800-53-v5", "ISO 27001 dev": "iso-27001", "CWE dev": "cwe"}


def trial_run_name(seed: str, standard_slug: str) -> str:
    """The dev-trials.log name of one seed's step-6 retrieval run on one standard."""
    return f"w2_dev_s6a_{seed}_{standard_slug}"


def trial_lines(seed: str, scores: Scores, meta: dict[str, Any], now: str) -> list[dict[str, Any]]:
    """One dev-trials.log record per standard for a seed (same fields as run_eval writes)."""
    lines = []
    for set_name, standard_slug in TRIAL_SETS.items():
        mean, low, high = mean_ci(scores[set_name]["recall@5"])
        lines.append(
            {
                "time": now,
                "run_name": trial_run_name(seed, standard_slug),
                "config": {
                    "method": "hybrid (step 1b) with a fine-tuned bge-m3 (step 6a)",
                    "model": seed,
                    "weights_sha256": meta.get("weights_sha256"),
                    "split": {"part": "dev"},
                    "rrf_k": RRF_K,
                    "depth": DEPTH,
                },
                "n_cases": len(scores[set_name]["recall@5"]),
                "recall@5": mean,
                "recall@5_ci": [low, high],
            }
        )
    return lines


def trial_key(run_name: str, weights: Any) -> str:
    """What identifies one logged trial: its run name and its weights' hashes."""
    return f"{run_name} {json.dumps(weights, sort_keys=True)}"


def log_new_trials(
    log_path: Path, seeds: dict[str, Scores], seed_meta: dict[str, dict[str, Any]]
) -> int:
    """Append each seed's per-standard DEV trials to dev-trials.log once (EVAL-RULES §8).

    A line already logged (same run name AND same weights hashes) is skipped, so
    regenerating the report never adds duplicates, while a re-trained seed under the same
    name (other weights) is logged again. Returns the number of lines added.
    """
    logged = set()
    if log_path.exists():
        for raw in log_path.read_text(encoding="utf-8").splitlines():
            if raw.strip():
                old = json.loads(raw)
                logged.add(trial_key(old["run_name"], old["config"].get("weights_sha256")))
    now = datetime.now(UTC).isoformat(timespec="seconds")
    new = [
        line
        for seed, scores in seeds.items()
        for line in trial_lines(seed, scores, seed_meta[seed], now)
        if trial_key(line["run_name"], line["config"]["weights_sha256"]) not in logged
    ]
    if new:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            for line in new:
                f.write(json.dumps(line, sort_keys=True) + "\n")
    return len(new)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """The input folders and the output file (defaults: the real data and docs/)."""
    parser = argparse.ArgumentParser(description="Step 6: fine-tuned seeds vs base step 1b, DEV")
    parser.add_argument(
        "--candidates-dir",
        type=Path,
        default=CANDIDATE_DIR.parent,
        help="folder holding step1b/ and step6-seed<n>/",
    )
    parser.add_argument("--topics", type=Path, default=config.TOPICS_JSONL)
    parser.add_argument("--splits-dir", type=Path, default=config.REPO_ROOT / "splits")
    parser.add_argument("--out", type=Path, default=REPORT_PATH)
    parser.add_argument(
        "--trials-log",
        type=Path,
        default=config.RESULTS_DIR / "dev-trials.log",
        help="where each seed's DEV trials are logged once (tests pass a temporary file)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Check every input, score base and each present seed, print the gate, write the report."""
    args = parse_args(argv)
    seed_dirs = {seed_name(s): args.candidates_dir / seed_name(s) for s in SEEDS}
    present = {name: folder for name, folder in seed_dirs.items() if folder.is_dir()}
    if not present:
        raise SystemExit(
            f"no step-6 candidates yet (no step6-seed1..3 in {args.candidates_dir}); "
            f"nothing written to {args.out}"
        )
    dev_ids = dev_case_ids(args.splits_dir)
    base_dir = args.candidates_dir / "step1b"
    base_meta = read_meta(base_dir)
    base_run = read_run(base_dir)
    check_rows(base_run, dev_ids, BASE)
    seed_runs: dict[str, Run] = {}
    seed_meta: dict[str, dict[str, Any]] = {}
    for name, folder in present.items():
        seed_meta[name] = read_meta(folder)
        check_seed_meta(seed_meta[name], base_meta, name)
        seed_runs[name] = read_run(folder)
        check_rows(seed_runs[name], dev_ids, name)
        check_paired(base_run, seed_runs[name], name)
    neighbours = direct_neighbours({t.cre_id: t.parent_cre_ids for t in read_topics(args.topics)})
    base = score_sets(base_run, neighbours)
    seeds = {name: score_sets(run, neighbours) for name, run in seed_runs.items()}
    print(gate_text(seeds, base))
    print(f"spread: {spread_text(seeds, base)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build_report(base, seeds, base_meta, seed_meta), encoding="utf-8")
    print(f"wrote {args.out}")
    added = log_new_trials(args.trials_log, seeds, seed_meta)
    print(f"dev-trials.log: {added} new line(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
