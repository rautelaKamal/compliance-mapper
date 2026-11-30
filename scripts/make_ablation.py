"""Generate docs/ABLATION.md: one row per week-2 step, on DEV only (docs/EVAL-RULES.md).

Run: uv run python -m scripts.make_ablation

For every step it pools the per-standard DEV runs into:
- combined DEV = NIST dev + ISO 27001 dev + CWE dev (the decision set), and
- pool DEV = ISO 27001 dev + CWE dev (the secondary set), next to NIST dev.
Then, on combined DEV recall@5, with the paired bootstrap:
- vs the PREVIOUS ADOPTED step -> keep, unless the CI is entirely below zero; a kept
  step whose CI includes zero is NOT adopted if it adds cost (ties go to the simpler
  configuration; EVAL-RULES section 6, added 2026-11-30);
- vs the BASELINE -> "improvement" only if the CI is entirely above zero.
Settings that were only tried (not steps) are listed separately, and the total number
of DEV runs in results/dev-trials.log is shown, because many comparisons mean some
"wins" are luck.
"""

import json
from pathlib import Path
from typing import Any

from compliance_mapper import config
from compliance_mapper.bootstrap import bootstrap_ci, paired_bootstrap, per_case_scores, verdict
from compliance_mapper.diagnostics import is_policy_case
from compliance_mapper.pooling import pool_results
from compliance_mapper.records import read_topics
from compliance_mapper.splits import section_id_of
from compliance_mapper.week1_report import Parents, count_tree_near_misses, parent_map

NIST, ISO, CWE = "NIST 800-53 v5", "ISO 27001", "CWE"
# Step 4's threshold is picked on DEV and its precision is read on the same DEV cases.
DEV_OPTIMISM_NOTE = (
    "The threshold is chosen and measured on the same DEV cases, so DEV precision at the "
    "chosen threshold is optimistic; the locked TEST half, scored once at the end of the "
    "project, gives the honest number."
)
# (label, what changed, {standard: run name}) in the order the steps were taken.
STEPS: list[tuple[str, str, dict[str, str]]] = [
    (
        "baseline",
        "dense bge-m3, exact cosine (week 1); NIST query = title + OSCAL statement",
        {
            NIST: "w2_dev_baseline_nist_title-statement",
            ISO: "w2_dev_baseline_iso-27001",
            CWE: "w2_dev_baseline_cwe",
        },
    ),
    (
        "step 1",
        "+ Postgres full-text, fused with dense by RRF (k=60, depth 50 per list)",
        {
            NIST: "w2_dev_s1_hybrid-rrf60_nist",
            ISO: "w2_dev_s1_hybrid-rrf60_iso-27001",
            CWE: "w2_dev_s1_hybrid-rrf60_cwe",
        },
    ),
]
# Steps written down BEFORE they were run (owner's rule: one pre-declared hybrid variant,
# judged by the same rules, logged whatever the result, no further hybrid variants).
# (label, declared on, short change for the table, full declaration, runs)
DECLARED: list[tuple[str, str, str, str, dict[str, str]]] = [
    (
        "step 1b",
        "2026-11-29",
        "step 1, but the full-text side uses the title only (pre-declared)",
        "Pre-declared hybrid variant: the FULL-TEXT side uses the title only (the first line "
        "of the query; for NIST that is the OpenCRE title, for ISO 27001 and CWE the query "
        "has one line, so it is unchanged); the DENSE side is unchanged (NIST: title + OSCAL "
        "statement); RRF k=60 and depth 50 unchanged. Judged on combined DEV with the paired "
        "bootstrap, same keep/improvement rules, vs the previous kept step (step 1) and vs "
        "the baseline. Logged whatever the result; no further hybrid variants after it.",
        {
            NIST: "w2_dev_s1b_hybrid-rrf60-fts-title_nist",
            ISO: "w2_dev_s1b_hybrid-rrf60-fts-title_iso-27001",
            CWE: "w2_dev_s1b_hybrid-rrf60-fts-title_cwe",
        },
    ),
    (
        "step 3",
        "2026-11-29",
        "step 1b + re-rank its top 50 with BAAI/bge-reranker-base (pre-declared)",
        "Re-rank with a cross-encoder. Retriever = the configuration currently kept in "
        "this table: **step 1b** (RRF k=60, depth 50, of dense bge-m3 on the full query and "
        "Postgres full-text on the title only; NIST query = title + OSCAL statement). Each "
        "DEV query's top-50 candidates are cached to disk first (scripts.cache_candidates, "
        "bge-m3 only), then bge-m3 is gone (separate process) before the reranker is "
        "loaded. Reranker: **BAAI/bge-reranker-base**, Hugging Face revision 2cfc18c, "
        "12-layer XLM-RoBERTa, 1,112 MB fp32 weights (~556 MB in fp16 on MPS), MIT, "
        "English + Chinese. Chosen over BAAI/bge-reranker-v2-m3 (2,271 MB, 24 layers): it "
        "is the smallest bge reranker, half the memory and about half the compute, and "
        "our texts are English, so v2-m3's multilingual training adds nothing; the laptop "
        "has 8 GB. Top-N = 50: all cached candidates are re-ranked, the final top 10 is "
        "scored. Input: at most 512 tokens per pair (the model's limit); the query keeps "
        "at most 256 tokens and the topic text gets the rest (512 - 4 special tokens - "
        "query tokens), both cut from the end; the same rule for every run, with the cut "
        "counts reported. Judged on combined DEV vs step 1b and vs the baseline, same rules.",
        {
            NIST: "w2_dev_s3_rerank-base-top50_nist-800-53-v5",
            ISO: "w2_dev_s3_rerank-base-top50_iso-27001",
            CWE: "w2_dev_s3_rerank-base-top50_cwe",
        },
    ),
    (
        "step 3b",
        "2026-11-30",
        "RRF (k=60) of the step-1b rank and the reranker rank, top 50 (pre-declared)",
        "Owner's single pre-declared reranking variant: final order = RRF (k=60) of each "
        "candidate's step-1b rank and its bge-reranker-base rank (instead of the reranker "
        "alone), over the same top-50 candidates; top 10 scored. Reranker, revision, "
        "truncation and candidates exactly as in step 3. Scores: the step-3 run saved only "
        "each query's top 10, so the reranker is re-run once with identical settings "
        "(`scripts.rerank_candidates --scores-only`) to save all 50 scores; that re-run must "
        "reproduce the saved step-3 top 10 for every case, otherwise the variant is not "
        "computed. Fusion then needs no model (`scripts.fuse_rerank`). Judged on combined "
        "DEV vs the previous kept step (step 1b) and vs the baseline, same rules; logged "
        "whatever the result; then the LLM verifier.",
        {
            NIST: "w2_dev_s3b_rrf-1b-rerank_nist-800-53-v5",
            ISO: "w2_dev_s3b_rrf-1b-rerank_iso-27001",
            CWE: "w2_dev_s3b_rrf-1b-rerank_cwe",
        },
    ),
    (
        "step 4",
        "2026-11-30",
        "step 1b + LLM verifier (gemini-3.8-flash) re-orders the top 10 (pre-declared)",
        "LLM verifier on the last ADOPTED step, **step 1b** (step 3b was kept but not "
        "adopted). Amended on 2026-11-30, before any API call: prompt `v1` -> `v2` (letter "
        "labels, no ids), auto-accept without a verdict condition, and a cache key that "
        "covers the whole prompt. For each DEV case, ONE call to **Gemini "
        "`gemini-3.8-flash`** (listed as Stable and free of charge on the free tier on "
        "Google's models and pricing pages, checked 2026-11-30) via LangChain "
        "(`langchain-google-genai` 4.5.3) with Pydantic structured output (`Verification`: "
        "one judgement per shown candidate, with its letter label, a verdict "
        "match|related|no_match and a confidence 0-1). Temperature 0; client retries off; "
        "**no fallback** (one model per reported number); the key is read only from this "
        "repo's `.env`. Input: the query (NIST title + OSCAL statement; ISO 27001 and CWE "
        "titles) and step 1b's top **K = 10** candidates in retriever order, labelled "
        "**A-J**; the prompt does not name OpenCRE. Each candidate is shown as topic text "
        "only: the topic name + the linked "
        "texts of other standards, with the case's standard held out (already capped at "
        "2,000 characters by `topic_text`; no further cut). No CRE id, and nothing that is "
        "only an identifier of the candidate, is sent; the code maps the labels back to "
        "topics and never sends that mapping. Prompt `v2` "
        "(`compliance_mapper/verifier.py`, `build_prompt`). Order: verdict (match, "
        "related, no_match), then confidence, then retriever rank; candidates 11-50 keep "
        "their order after them; a malformed answer (defined below) keeps the retriever "
        "order. Every answer is cached (`data/processed/llm_cache/`). The cache key is "
        "made of the model, a hash of the prompt template (fixed wording + prompt version "
        "+ output schema), a hash of the full rendered prompt, the candidate list in shown "
        "order, and the settings (temperature, K), so any prompt change forces new calls. "
        "A full run from an empty cache makes exactly **254 calls** "
        "(`scripts.verify_candidates --dry-run`), 6 s apart; the run stops at the first "
        "API error and resumes from the cache. Free-tier per-minute and per-day limits for "
        "this model are not stated on Google's docs pages (they point to the AI Studio "
        "project page). **Confidence threshold** (EVAL-RULES §6): per case, the top-1 "
        "after verification is auto-accepted if its confidence >= threshold; it counts as "
        "correct if it is in that case's gold set. Precision = correct auto-accepted cases "
        "/ auto-accepted cases, with a 95% bootstrap CI. Coverage = auto-accepted cases / "
        "all 254 DEV cases. Malformed answers (that do not judge every shown candidate "
        "exactly once) count as not accepted, and their number is reported. The threshold "
        "is the lowest value in {0.5, 0.6, 0.7, 0.8, 0.9} whose precision on combined DEV "
        "has a 95% CI lower bound >= 0.70, with coverage reported next to it; if none "
        "reaches 0.70, the threshold is reported as none, and the target is not lowered. "
        + DEV_OPTIMISM_NOTE
        + " Judged on combined DEV vs step 1b and vs the baseline; it adds one API call "
        "per query, so a tie is not adopted. Logged whatever the result. Leakage caveat: "
        "the LLM may have seen OpenCRE's mappings or the standards in pre-training; the "
        "held-out index cannot control that, and hiding the ids does not remove it.",
        {
            NIST: "w2_dev_s4_verify-gemini-3.8-flash_nist-800-53-v5",
            ISO: "w2_dev_s4_verify-gemini-3.8-flash_iso-27001",
            CWE: "w2_dev_s4_verify-gemini-3.8-flash_cwe",
        },
    ),
]
THRESHOLD_FILE = "w2_dev_s4_verify-gemini-3.8-flash_threshold.json"

# Ideas written down for later. NOT declared and NOT run: each would need its own dated
# declaration in DECLARED (with an exact rule) before anything is run.
POSSIBLE_LATER: list[tuple[str, str, str]] = [
    (
        "topic text v2",
        "2026-11-30",
        "Strip bare identifiers from topic index texts: linked sections whose text is only "
        "an ID, such as `C6`, `7.1` or `WSTG-SESS-01`, carry no meaning for the reranker or "
        "the embedder (seen in docs/rerank-diagnosis.md). This changes the index text of "
        "every topic, so it is not a variant of one step: it would be a new declared step "
        "with an exact stripping rule, a re-embed of every `exclude:<X>` variant, a re-run "
        "of the leakage report, and a full re-run of every kept step on DEV.",
    ),
]

# Settings tried that are not steps (shown for the multiple-comparisons record).
TRIALS: list[tuple[str, dict[str, str]]] = [
    (
        "full-text only (no dense), ts_rank normalization 1",
        {
            NIST: "w2_dev_trial_fulltext_nist",
            ISO: "w2_dev_trial_fulltext_iso-27001",
            CWE: "w2_dev_trial_fulltext_cwe",
        },
    ),
]


# Steps that add cost (a model, latency or API calls) over the step they are compared
# with. EVAL-RULES section 6 (added 2026-11-30, after step 3b was measured): such a step
# is adopted only if it is a clear improvement over the previous adopted step; a tie goes
# to the simpler configuration. The reason is cost, not accuracy.
ADDS_COST: dict[str, str] = {
    "step 3": "adds a second model (bge-reranker-base) and its latency",
    "step 3b": "adds a second model (bge-reranker-base) and its latency",
    "step 4": "adds one LLM API call per query",
}
NOT_ADOPTED = "kept, no difference; not adopted: equal on combined DEV, costlier"


def decide(low: float, high: float, adds_cost: bool) -> str:
    """Keep/drop/adopt a step from its paired CI vs the previous ADOPTED step.

    - CI entirely below zero -> "drop" (it clearly makes things worse);
    - CI includes zero and the step adds cost -> not adopted (a tie goes to the simpler
      configuration);
    - otherwise -> "keep" (adopted; the next step is compared with it).
    """
    if high < 0:
        return "drop"
    if low <= 0 and adds_cost:
        return NOT_ADOPTED
    return "keep"


def has_results(runs: dict[str, str]) -> bool:
    """True once every run of a step has a result file (a declared step may not be run yet)."""
    return all((config.RESULTS_DIR / f"{name}.json").exists() for name in runs.values())


def load(run_name: str) -> dict[str, Any]:
    """Read results/<run_name>.json and check it is a DEV run (the table is DEV only)."""
    result: dict[str, Any] = json.loads(
        (config.RESULTS_DIR / f"{run_name}.json").read_text(encoding="utf-8")
    )
    if result["config"].get("split", {}).get("part") != "dev":
        raise SystemExit(f"{run_name} is not a DEV run; the ablation table is DEV only")
    return result


def sets_for(runs: dict[str, str]) -> dict[str, dict[str, Any]]:
    """The three result sets of one step: combined DEV, NIST dev and pool DEV."""
    nist, iso, cwe = load(runs[NIST]), load(runs[ISO]), load(runs[CWE])
    return {
        "combined": pool_results([nist, iso, cwe], "combined"),
        "nist": nist,
        "pool": pool_results([iso, cwe], "pool"),
    }


def r5(result: dict[str, Any]) -> str:
    """recall@5 with its 95% CI, e.g. '0.2867 [0.213, 0.367]'."""
    low, high = result["metrics_ci"]["recall@5"]
    return f"{result['metrics']['recall@5']:.4f} [{low:.3f}, {high:.3f}]"


def diff_cell(a: dict[str, Any], b: dict[str, Any]) -> tuple[str, dict[str, float]]:
    """Paired recall@5 difference (b - a) with its CI, as text and as numbers."""
    d = paired_bootstrap(a["cases"], b["cases"], a["config"]["k_max"])["recall@5"]
    return f"{d['diff']:+.4f} [{d['low']:+.3f}, {d['high']:+.3f}]", d


def policy_excluded_r5(nist: dict[str, Any]) -> str:
    """Diagnostic: NIST dev recall@5 without the 'XX-1 Policy and Procedures' cases."""
    kept = [c for c in nist["cases"] if not is_policy_case(section_id_of(c["case_id"]))]
    values = per_case_scores(kept, nist["config"]["k_max"])["recall@5"]
    low, high = bootstrap_ci(values)
    return f"{sum(values) / len(values):.4f} [{low:.3f}, {high:.3f}] (n={len(values)})"


def near_miss_cell(result: dict[str, Any], parents: Parents) -> str:
    """Diagnostic near miss @10: share of cases with no gold topic in the top 10 but with a
    parent, child or sibling of a gold topic in the top 10 (EVAL-RULES section 7)."""
    n_near = count_tree_near_misses(result["cases"], parents)
    n = result["metrics"]["n_cases"]
    return f"{n_near / n:.4f} ({n_near}/{n})"


def malformed_count(report: dict[str, Any]) -> int:
    """How many answers were malformed (did not judge every shown candidate exactly once).

    Uses the threshold file's optional "malformed_answers" entry (a count or a list of
    cases) when it has one, else the length of its "verifier_failures" list.
    """
    value = report.get("malformed_answers", report["verifier_failures"])
    return len(value) if isinstance(value, list) else int(value)


def threshold_section() -> list[str]:
    """Step 4's confidence-threshold table (combined DEV), once its result file exists.

    Precision and coverage follow the step-4 declaration; the optimism note is repeated
    because the threshold is chosen and measured on the same DEV cases.
    """
    path = config.RESULTS_DIR / THRESHOLD_FILE
    if not path.exists():
        return []
    r = json.loads(path.read_text(encoding="utf-8"))
    n = r["n_cases"]
    lines = [
        "## Step 4: confidence threshold (combined DEV)",
        "",
        f"Rule: {r['rule']}. From `{path.name}`.",
        "",
        "Per case, the top-1 after verification is **auto-accepted** if its confidence >= "
        "threshold; everything else goes to human review. It is **correct** if it is in "
        "that case's gold set. **Precision** = correct auto-accepted cases / auto-accepted "
        f"cases, with a 95% bootstrap CI. **Coverage** = auto-accepted cases / all {n} DEV "
        "cases. **Malformed answers** (that do not judge every shown candidate exactly "
        "once) count as not accepted.",
        "",
        "| threshold | auto-accepted | sent to review | coverage | precision [95% CI] |",
        "|---:|---:|---:|---:|---|",
    ]
    for row in r["grid"]:
        precision = "— (nothing accepted)"
        if row["precision"] is not None:
            low, high = row["precision_ci"]
            precision = f"{row['precision']:.4f} [{low:.3f}, {high:.3f}]"
        lines.append(
            f"| {row['threshold']} | {row['accepted']} | {row['sent_to_review']} "
            f"| {row['coverage']:.4f} | {precision} |"
        )
    chosen = r["chosen_threshold"]
    lines += [
        "",
        f"**Chosen threshold: {chosen}.**"
        if chosen is not None
        else f"**No threshold reaches a precision CI lower bound of {r['precision_target']}"
        "** (the target is not lowered).",
        f" Malformed answers: {malformed_count(r)} of {n}. Tokens reported by the "
        f"provider: {r['tokens']['input_tokens']} in, {r['tokens']['output_tokens']} out.",
        "",
        f"**Note:** {DEV_OPTIMISM_NOTE}",
        "",
    ]
    return lines


def reranker_cost_note() -> str:
    """The reranker's measured cost, read from results/rerank_report_top50.json (step 3)."""
    path = config.RESULTS_DIR / "rerank_report_top50.json"
    if not path.exists():
        return ""
    r = json.loads(path.read_text(encoding="utf-8"))
    return (
        f" Measured in the step-3 run (`{path.name}`): {r['seconds_per_query_mean']} s per "
        f"query on average, model load {r['model_load_seconds']} s, peak RSS "
        f"{r['peak_rss_mb']:.0f} MB, MPS memory {r['mps_allocated_mb']:.0f} MB."
    )


def count_trials(path: Path) -> int:
    """Number of DEV runs recorded in results/dev-trials.log (0 if it does not exist)."""
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def main() -> int:
    """Compute every row and write docs/ABLATION.md."""
    parents = parent_map(read_topics(config.TOPICS_JSONL))
    rows = []
    baseline = sets_for(STEPS[0][2])
    previous_adopted = baseline
    run_steps = STEPS + [(label, short, runs) for label, _date, short, _text, runs in DECLARED]
    for label, change, runs in run_steps:
        if not has_results(runs):
            continue
        sets = sets_for(runs)
        compared_with = previous_adopted  # the step this one is judged against
        if label == "baseline":
            vs_prev, vs_base, keep, claim = "—", "—", "baseline", "—"
        else:
            vs_prev, d_prev = diff_cell(previous_adopted["combined"], sets["combined"])
            vs_base, d_base = diff_cell(baseline["combined"], sets["combined"])
            keep = decide(d_prev["low"], d_prev["high"], label in ADDS_COST)
            claim = verdict(d_base["low"], d_base["high"])
        rows.append((label, change, sets, vs_prev, vs_base, keep, claim, compared_with))
        if keep in ("keep", "baseline"):
            previous_adopted = sets

    lines = [
        "# Week-2 ablation table (DEV only)",
        "",
        "_Generated by `uv run python -m scripts.make_ablation` from `results/w2_dev_*.json`. "
        "Do not edit by hand. Rules: `docs/EVAL-RULES.md` §6 and §8._",
        "",
        "Metric: recall@5 with its 95% bootstrap CI. **Combined DEV** = NIST dev + ISO 27001 "
        "dev + CWE dev; it is the decision set. Differences are paired bootstraps on "
        "combined DEV. **Keep** unless the CI vs the previous adopted step is entirely "
        "below zero; a kept step whose CI includes zero is **not adopted** if it adds cost "
        "(model size, latency, API calls), so a tie goes to the simpler configuration and "
        "the next step is compared with the last adopted one. That adoption rule was added "
        "on 2026-11-30, after step 3b was measured, because of cost, not accuracy "
        "(EVAL-RULES §6 change log). **Improvement** only if the CI vs the baseline is "
        "entirely above zero.",
        "",
        "| step | change | combined DEV | NIST dev | pool DEV (ISO+CWE) | Δ vs previous "
        "adopted [paired CI] | Δ vs baseline [paired CI] | decision | vs baseline |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, change, sets, vs_prev, vs_base, keep, claim, _prev in rows:
        n = sets["combined"]["metrics"]["n_cases"]
        lines.append(
            f"| {label} | {change} | {r5(sets['combined'])} (n={n}) | {r5(sets['nist'])} "
            f"| {r5(sets['pool'])} | {vs_prev} | {vs_base} | {keep} | {claim} |"
        )
    lines += [
        "",
        "Cost added by a step (used only by the adoption rule): "
        + "; ".join(f"{label}: {cost}" for label, cost in ADDS_COST.items())
        + "."
        + reranker_cost_note(),
    ]
    lines += [
        "",
        "## Pre-declared steps",
        "",
        "Written here before they were run; the commit history shows the order.",
        "",
        *[
            f"- **{label}** (declared {date}; "
            f"{'run, see table above' if has_results(runs) else 'not run yet'}): {text}"
            for label, date, _short, text, runs in DECLARED
        ],
        "",
        "## Possible later steps (NOT declared, NOT run)",
        "",
        "Ideas only. Each needs its own dated declaration above before anything is run.",
        "",
        *[f"- **{label}** (noted {date}): {text}" for label, date, text in POSSIBLE_LATER],
        "",
        "## Per set, vs baseline (paired recall@5 difference)",
        "",
        "Shown for transparency; decisions use combined DEV only.",
        "",
        "| step | NIST dev Δ [paired CI] | pool DEV Δ [paired CI] |",
        "|---|---|---|",
    ]
    for label, _change, sets, *_rest in rows[1:]:
        nist_d, _ = diff_cell(baseline["nist"], sets["nist"])
        pool_d, _ = diff_cell(baseline["pool"], sets["pool"])
        lines.append(f"| {label} | {nist_d} | {pool_d} |")
    lines += [
        "",
        "## Per set, vs the previous adopted step (paired recall@5 difference)",
        "",
        "Shown for transparency; decisions use combined DEV only.",
        "",
        "| step | NIST dev Δ [paired CI] | pool DEV Δ [paired CI] |",
        "|---|---|---|",
    ]
    for label, _change, sets, *_rest, prev in rows[1:]:
        nist_d, _ = diff_cell(prev["nist"], sets["nist"])
        pool_d, _ = diff_cell(prev["pool"], sets["pool"])
        lines.append(f"| {label} | {nist_d} | {pool_d} |")
    lines += [
        "",
        *threshold_section(),
        "## Diagnostics (never the headline)",
        "",
        "Diagnostics explain errors; they are never used to keep, drop or claim a step.",
        "",
        "- **near miss @10** = share of cases with NO gold topic in the top 10 but WITH a "
        "parent, child or sibling of a gold topic (in OpenCRE's topic tree) in the top 10. "
        "A falling value can mean near misses turned into hits, or into far misses: read it "
        "next to recall, never alone.",
        "- **recall@5 without policy cases** = NIST dev recall@5 with the 'XX-1 Policy and "
        "Procedures' cases left out.",
        "",
        "| step | near miss @10, combined DEV | near miss @10, NIST dev | near miss @10, pool "
        "DEV | NIST dev recall@5 without policy cases |",
        "|---|---|---|---|---|",
        *[
            f"| {label} | {near_miss_cell(sets['combined'], parents)} "
            f"| {near_miss_cell(sets['nist'], parents)} | {near_miss_cell(sets['pool'], parents)} "
            f"| {policy_excluded_r5(sets['nist'])} |"
            for label, _c, sets, *_r in rows
        ],
        "",
        "## Other settings tried (not steps)",
        "",
        "| setting | combined DEV | NIST dev | pool DEV | Δ vs baseline [paired CI] |",
        "|---|---|---|---|---|",
    ]
    for name, runs in TRIALS:
        sets = sets_for(runs)
        vs_base, _ = diff_cell(baseline["combined"], sets["combined"])
        lines.append(
            f"| {name} | {r5(sets['combined'])} | {r5(sets['nist'])} | {r5(sets['pool'])} "
            f"| {vs_base} |"
        )
    n_trials = count_trials(config.RESULTS_DIR / "dev-trials.log")
    lines += [
        "",
        f"DEV runs recorded so far in `results/dev-trials.log`: **{n_trials}** (each "
        "standard's run counts once). With this many comparisons, some apparent wins will "
        "be luck (EVAL-RULES §8); the final configuration is confirmed once on TEST at the "
        "end of the project.",
        "",
    ]
    out = config.DOCS_DIR / "ABLATION.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
