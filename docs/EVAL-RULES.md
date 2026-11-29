# Evaluation rules

Written in week-2 step 0.6, **before any week-2 change**. These rules decide what counts
as a result and what counts as an improvement. After week 2 starts they can only change
with a dated entry in the change log at the bottom saying what changed and why.

Status: **draft for the owner's review.** Week 2 does not start until it is approved.
Items marked **[decision needed]** are proposals.

Counts quoted here come from scripts: `docs/case-counts.md` (`scripts/count_cases.py`),
`splits/*.json` (`scripts/make_splits.py`) and `docs/WEEK-1-RESULTS.md`
(`scripts/make_week1_report.py`).

---

## 1. Answer key and cases

- Gold = OpenCRE **expert** links (`Linked To`) only. `Automatically linked to` links are
  never gold and never counted.
- A **case** is one section with non-empty text and at least one expert link; its gold
  topics are its expert links (`compliance_mapper/eval_cases.py`).
- When a case's standard X is being tested, the index holds only the `exclude:X` topic
  texts: none of X's sections or links. For NIST this is enforced by
  `tests/test_index_check.py` and checked on real data by `scripts/check_index_leakage.py`.

## 2. Official query text for NIST 800-53 v5: title + OSCAL statement

**Decision:** the official NIST query is the OpenCRE title followed by the control's
official statement from the NIST OSCAL catalog (`--query-text title+statement`). Title
only stays as a second row, for robustness (a diagnostic).

**Why**, decided from step 0.1 and before any week-2 result:

- The product receives requirement-style sentences ("All admin logins need an OTP").
  A NIST statement is that kind of text; a title is not. Titles are 1–12 words (median 4).
  For 19 cases ("XX-1 Policy and Procedures") the only information is a two-letter
  family code.
- The statement is the official text of the requirement, from a pinned, public-domain
  source (`docs/opencre-data.md`). It joins to all 300 NIST cases, and none of it is in the
  index (0 of 300 titles and 0 of 1,769 statement lines found).
- The choice is **not** "the one that scored higher". On the paired comparison in step
  0.1, title + statement clearly improved recall@1 and MRR, but on recall@5 (the official
  metric) the paired CI included zero (`docs/WEEK-1-RESULTS.md`). We picked it for
  realism; its recall@5 advantage is unproven.

Other standards use their OpenCRE section text as the query.

## 3. Official test standards

Rule: a standard can be an official test standard only if **each half of a 50/50 split has
at least 100 expert cases** (at least 200 in total).

| standard | expert cases | after split (dev / test) | role |
|---|---:|---:|---|
| NIST 800-53 v5 | 300 | 150 / 150 | **official test standard** |
| ASVS | 277 | 138 / 139 | **easy case**: reported separately, never the headline (its wording echoes the CRE names; `docs/leakage-report.md`) |
| ISO 27001 | 93 | — | cannot be official alone |
| CWE | 116 | — | cannot be official alone |
| ISO 27001 + CWE, pooled | 209 | 104 / 105 | **[decision needed]** see below |

**[decision needed] ISO 27001 + CWE.** Neither qualifies alone. Two options:

- **(a) Recommended: a pooled secondary test set.** The split is already fixed in
  `splits/pool-iso-27001-cwe.json` (104 dev / 105 test). Each case is searched with its own
  standard held out (`exclude:ISO 27001` or `exclude:CWE`); only the scoring is pooled.
  It is reported next to NIST, never instead of it. Why: it checks that week-2 changes
  are not tuned to NIST's wording.
- **(b) Dev-only tuning data.** All 209 cases are used for tuning, and no test score is
  reported for them.

Under either option NIST stays the headline. Pooled scoring and the two extra embedding
variants are not built yet; they would be added before their first use.

## 4. Dev/test split

- Every split is 50/50 with the fixed seed `20261129`, stratified where possible: NIST by
  control family (20 families, each split within one case of half), ASVS by chapter, the
  pool by standard (`compliance_mapper/splits.py`). The split files are committed and
  never regenerated (`scripts/make_splits.py` refuses to overwrite).
- **All week-2+ tuning, comparisons and choices use the DEV half only.**
- **The TEST half is scored once at the end of each week**, with settings frozen
  beforehand, and is never used to choose settings. `run_eval --split test` refuses to
  run without `--final-test-run`. Test results go to `results/test/`, and each run is
  appended to `results/test/test-runs.log`.
- Every result file records which split it used: part, split file and its SHA-256
  (`config.split`).
- Honest caveat: in week 1, before the split existed, all 300 NIST cases were scored,
  test half included. So the test half is unseen only with respect to week-2+ tuning.
  The week-1 numbers were used for one decision, the query text in §2, and that decision
  rests on realism, not on those scores.

## 5. Official metric

- **Headline: recall@5 on the NIST TEST half, with its 95% bootstrap CI**, using the
  official query text (§2). The TEST half is scored only at the end of each week.
- recall@k = share of a case's gold topics that are in the top k, averaged over cases. Every
  NIST case has exactly one gold topic, so it equals "was the right topic in the top 5".
- Also shown in every results row, never as the headline: recall@1, recall@10 and MRR,
  each with its CI.

## 6. Error bars and the improvement rule

- Every results row carries 95% CIs from a **percentile bootstrap over cases**: 1,000
  resamples, seed `20261129` (`compliance_mapper/bootstrap.py`; stored as `metrics_ci`
  in each result file).
- Two runs on the **same cases** are compared with a **paired bootstrap** of the per-case
  differences (B − A), with cases matched by `case_id` (`scripts/compare_runs.py`).
- **A change counts as an improvement only if the paired 95% CI of the difference in
  recall@5 on DEV excludes zero (is entirely above 0).** If it includes zero, the result
  is "no clear difference". If it is entirely below zero, the change is worse.
- In week 2, each change is measured on DEV against the week-1 baseline
  (`results/w2_dev_baseline_nist_title-statement.json`). The difference from the previous
  step is also shown, for information. The ablation table has one row per step.

## 7. Diagnostics (never the headline)

Reported in results tables and clearly marked as diagnostics. They explain errors; they
are never used to claim an improvement.

- **Near miss @10**: the share of cases with no gold topic in the top 10 but with a
  parent, child or sibling of a gold topic (in OpenCRE's topic tree) in the top 10
  (`compliance_mapper/week1_report.py`). It is added as a column in week-2 step 2.
- **recall@5 excluding the "XX-1 Policy and Procedures" cases**: the same metric with the 19
  NIST policy cases left out, defined by `compliance_mapper.diagnostics.is_policy_case`
  (case-insensitive).
- **NIST title-only row** and the **ASVS easy-case row**.

## 8. Week-2 procedure (after approval)

One change at a time, each measured on DEV against the baseline with paired CIs:

1. Postgres full-text search + hand-written RRF hybrid.
2. Near-miss diagnostic column.
3. bge-reranker.
4. LLM verifier (Gemini free tier, Groq fallback), last.

At the end of the week: one TEST-half run with frozen settings, and the ablation table
updated.

---

## Change log

- 2026-11-29 — first version (week-2 step 0.6), before any week-2 change.
