# Evaluation rules

Written in week-2 step 0.6, **before any week-2 change**. These rules decide what counts
as a result and what counts as an improvement. After week 2 starts they can only change
with a dated entry in the change log at the bottom saying what changed and why.

Status: **approved by the owner on 2026-11-29**, amended by the owner on 2026-11-30; every
edit is listed in the change log.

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
| ISO 27001 + CWE, pooled | 209 | 104 / 105 | **secondary test set** (below) |

**ISO 27001 + CWE: pooled secondary test set** (option (a), chosen by the owner).

- The split is fixed in `splits/pool-iso-27001-cwe.json` (104 dev / 105 test). Each case
  is searched with its own standard held out (`exclude:ISO 27001` or `exclude:CWE`); only
  the scoring is pooled.
- It is reported **next to NIST, never instead of it**. NIST stays the headline.
- It is a **"no regression" check, not proof of gains**. With about 105 cases its 95% CI
  is wide (roughly ±0.06–0.09 on recall@5, depending on the level), so only large changes
  can show up in it.
- Limits of its queries: **CWE queries are titles only** (OpenCRE gives CWE entries as
  names, e.g. "Missing Encryption of Sensitive Data"). **ISO 27001 statements cannot be
  added**: the standard's text is copyrighted, so its queries stay the short OpenCRE
  section text.

## 4. Dev/test split

- Every split is 50/50 with the fixed seed `20261129`, stratified where possible: NIST by
  control family (20 families, each split within one case of half), ASVS by chapter, the
  pool by standard (`compliance_mapper/splits.py`). The split files are committed and
  never regenerated (`scripts/make_splits.py` refuses to overwrite).
- **All week-2+ tuning, comparisons and choices use the DEV half only.** Step 6's
  training settings (epochs, learning rate) are chosen earlier still, on a validation
  split of its training standards, which holds no DEV or TEST case; DEV is only used to
  score step 6 (change log, 2026-12-05; `docs/STEP6.md`).
- **Each TEST half (NIST, and the pooled ISO 27001 + CWE) is scored exactly once, at
  the end of the project**, with the final configuration chosen on DEV. It is never used
  to choose settings. **All weekly results are DEV only.** Since 2026-12-05 the final
  TEST run is on hold until step 6 is decided (change log); step 6 was adopted on DEV on
  2026-12-07, so the run scores the baseline, step 1b and step 6b (change log).
- `run_eval --split test` refuses to run without `--final-test-run` and a `--reason`;
  since 2026-12-05 (change log) so do `run_eval --split all`, `cache_candidates --split
  test` and `verify_candidates --split test`.
  Test results go to `results/test/`, and every test run is appended to
  `results/test/test-runs.log` with its reason. A test run outside the one final
  confirmation must also get a change-log entry here explaining why.
- Every result file records which split it used: part, split file and its SHA-256
  (`config.split`).
- Honest caveat: in week 1, before the split existed, all 300 NIST cases were scored,
  test half included. So the test half is unseen only with respect to week-2+ tuning.
  The week-1 numbers were used for one decision, the query text in §2, and that decision
  rests on realism, not on those scores.

## 5. Official metric

- **Headline: recall@5 on the NIST TEST half, with its 95% bootstrap CI**, using the
  official query text (§2), measured once at the end of the project (§4). Until then,
  every reported number is a DEV number and is labelled as one.
- recall@k = share of a case's gold topics that are in the top k, averaged over cases. Every
  NIST case has exactly one gold topic, so it equals "was the right topic in the top 5".
- Also shown in every results row, never as the headline: recall@1, recall@10 and MRR,
  each with its CI.
- **Secondary metric (declared 2026-12-05, before any TEST number): hierarchy-aware
  recall@5.** A gold topic counts as found if it, or a **direct** parent or child of it
  in OpenCRE's topic tree (`Is Part Of` / `Contains`; not `Related`, not siblings), is in
  the top 5. Per case: found gold topics / all gold topics; averaged over cases. It is
  always labelled secondary: strict recall@5 stays the primary metric and the headline,
  and it decides nothing. Reported for the step-6 DEV comparison and in the final TEST
  report. (Near miss @10, §7, is a different diagnostic: top 10, siblings included,
  misses only.)

## 6. Error bars and the improvement rule

- Every results row carries 95% CIs from a **percentile bootstrap over cases**: 1,000
  resamples, seed `20261129` (`compliance_mapper/bootstrap.py`; stored as `metrics_ci`
  in each result file). The one exception is the LLM verifier's auto-accept precision,
  which uses the Wilson score interval (the threshold bullet below).
- Two runs on the **same cases** are compared with a **paired bootstrap** of the per-case
  differences (B − A), with cases matched by `case_id` (`scripts/compare_runs.py`).
- Decisions use the **combined DEV set**: NIST dev (150) + pool dev (104) = **254 cases**.
  NIST dev and pool dev are also shown separately in every row.
- **Keep or drop a step:** a step is kept only if its paired 95% CI of the recall@5
  difference **vs the previous ADOPTED step** on combined DEV is **not entirely below
  zero** (that is, it does not clearly make things worse).
- **Adopting a kept step (added 2026-11-30, after seeing step 3b):** a step that is kept
  but shows **no clear difference vs the previous adopted step** (its paired CI includes
  zero) is **not adopted if it adds cost** over that step (model size, latency, API
  calls); ties go to the simpler configuration. It is recorded as "kept, no difference;
  not adopted: equal on combined DEV, costlier", and the next step is compared with the
  last ADOPTED step. The rule is applied to every step, step 1 included (change log,
  2026-11-30, cold review). This rule is about cost, not accuracy: it was written after
  step 3b was measured, because 3b tied with step 1b while adding a second model and its
  latency.
- **Claiming an improvement:** a change counts as an improvement only if the paired 95%
  CI of the recall@5 difference **vs the DEV baseline** (week-1 dense search, official
  query text) is **entirely above zero**. If it includes zero, the verdict is "no clear
  difference".
- The ablation table (`docs/ABLATION.md`, generated) shows both differences for every
  step: vs the previous adopted step and vs the baseline, each with its paired CI.

- **Confidence threshold (LLM verifier):** per case, the top-1 after verification is
  **auto-accepted** only if its **verdict is "match" AND its confidence ≥ the
  threshold**; a confident "no match" (or "related") is never auto-accepted. It is
  correct if it is in the case's gold set. The threshold is the **lowest** value in the
  pre-declared grid whose auto-accept precision on combined DEV has a **95% CI lower
  bound ≥ 0.70**. That CI is the **95% Wilson score interval** for a proportion (correct
  auto-accepted / auto-accepted), not the percentile bootstrap. Why: when the few
  accepted cases are all correct (e.g. 3 of 3), every bootstrap resample has precision
  1.0, so the bootstrap CI collapses to [1.0, 1.0] and a threshold that accepts almost
  nothing would pass. The Wilson interval stays wide when few cases are accepted.
  Coverage (the share auto-accepted vs sent to review) is always reported next to
  precision. If no threshold reaches 0.70, that is reported as the result; the target is
  not lowered. For step 5 ("abstain", added 2026-12-03), auto-accept also needs the
  model's `none_fit` answer to be false: when it says no candidate fits, the case always
  goes to human review.
- **One model per reported number:** scored runs use one LLM and no fallback (since
  2026-12-02 that LLM is Groq `openai/gpt-oss-120b`; Gemini is not a fallback either). A
  fallback is allowed only in the live API later.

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

## 8. Multiple comparisons

With many ablations and settings, some "wins" will be luck: at 95%, about 1 in 20
comparisons of two equally good settings will still look like a clear difference. To
keep that visible:

- **Every setting tried is logged**, including failures and dead ends: RRF k, full-text
  vs vector weighting, candidate depth, reranker top-N, confidence threshold, verifier
  prompt. `run_eval` appends one line per DEV run to `results/dev-trials.log`
  automatically (time, run name, full config, recall@5 and CI), so nothing tried can be
  left out.
- The final configuration is picked on DEV and **confirmed once on TEST** (§4). A DEV
  win that does not hold up on TEST is reported as such.

## 9. Owner-written plain-English rules (planned for weeks 3–4)

- About **30 hand-written plain-English rules** (e.g. "All admin logins need an OTP"),
  each with its expected topic(s) **labelled before anything is run on them**. The
  labels are committed first, so they cannot be adjusted to fit the output.
- Reported **separately** from the NIST and pooled numbers, with their limits stated:
  the set is small (wide CIs) and written by the owner, who also built the system.

## 10. Week-2 procedure

One change at a time, each measured on combined DEV with paired CIs vs the previous
adopted step and vs the baseline (§6):

1. Postgres full-text search + hand-written RRF hybrid.
2. Near-miss diagnostic column.
3. bge-reranker.
4. LLM verifier (one free-tier LLM, no fallback in scored runs, §6: Groq
   `openai/gpt-oss-120b` since 2026-12-02, after the Gemini free-tier models failed), last.

At the end of the week: the ablation table updated, DEV only. No TEST run (§4).

---

## Change log

- 2026-11-29 — first version (week-2 step 0.6), before any week-2 change.
- 2026-11-29 — owner approval, with five edits:
  1. ISO 27001 + CWE: option (a), a pooled secondary test set, reported next to NIST and
     never instead of it; noted as a no-regression check with a wide CI; noted that CWE
     queries are titles only and ISO statements cannot be added (copyright). (§3)
  2. Each test half (NIST, pooled ISO+CWE) is run exactly once, at the end of the
     project, with the final configuration chosen on DEV; weekly results are DEV only;
     every test run is logged with its reason. (§4, §5)
  3. Keep/drop decisions use the combined DEV set (254 cases), with NIST dev and pool dev
     shown separately; a step is kept unless its paired recall@5 CI vs the previous step
     is entirely below zero; improvement claims are vs the DEV baseline; both
     differences are shown in the ablation table. (§6)
  4. Multiple comparisons: every setting tried is appended to `results/dev-trials.log`;
     the final configuration is picked on DEV and confirmed once on TEST. (§8)
  5. Plan for weeks 3–4: about 30 owner-written plain-English rules, labelled before
     anything is run, reported separately with their limits. (§9)
- 2026-11-30 — owner decisions after step 3b (§6):
  1. A kept step with no clear difference vs the previous step is not adopted if it adds
     cost (model size, latency, API calls); ties go to the simpler configuration. Added
     **after** seeing step 3b (vs step 1b: −0.005, CI including zero, while adding the
     reranker model and about 2 s per query); the reason is cost, not accuracy. Step 3b is
     recorded as "kept, no difference; not adopted"; the LLM verifier builds on step 1b.
  2. Confidence threshold: the lowest threshold on combined DEV whose auto-accept
     precision has a 95% CI lower bound ≥ 0.70, with coverage always reported; if none
     reaches 0.70, say so and do not lower the target.
  3. Groq fallback OFF in scored runs: one model per reported number; a fallback only in
     the live API later.
- 2026-11-30 — cold review before any API call (step 4 not run; no run's results
  change) (§6, §10):
  1. Wording: the keep/drop rule compares a step with the previous **ADOPTED** step. It
     said "the PREVIOUS kept step", while the adoption bullet and
     `scripts/make_ablation.py` already used the last adopted step. The adoption bullet,
     the ablation-table bullet and §10 now say "previous adopted step" too.
  2. The precision CI of the confidence threshold is the **95% Wilson score interval**,
     not the percentile bootstrap. With a few accepted cases that are all correct (e.g. 3
     of 3) the bootstrap CI collapses to [1.0, 1.0] and would let a threshold with tiny
     coverage pass. Made before any API call; found in the cold review.
  3. The adoption rule is applied to every step, including step 1. Step 1 adds a Postgres
     full-text query and the RRF fusion (latency) and showed no clear difference vs the
     baseline (`docs/ABLATION.md`), so it is recorded as "kept, no difference; not
     adopted", and step 1b is compared with the baseline instead of step 1. Step 1b costs
     the same as step 1, so it is also listed as adding cost over the baseline; it is a
     clear improvement there, so it stays adopted. No decision other than step 1's record
     changes: step 1b is kept, step 3 dropped, step 3b not adopted, and step 4 still
     builds on step 1b.
- 2026-11-30 — owner decisions on the cold review, before any API call (§6):
  1. The Wilson score interval for the threshold's precision CI and applying the adoption
     rule to step 1 (entry above) are **approved by the owner**.
  2. **Correction to the auto-accept rule:** the top-1 is auto-accepted only if its
     verdict is "match" AND its confidence ≥ the threshold. The previous wording
     ("confidence ≥ threshold", whatever the verdict) would have auto-accepted a
     confident "no match". Corrected before any call; tested by
     `tests/test_verifier.py::test_a_confident_non_match_is_never_auto_accepted`.
- 2026-12-02 — owner decision, before anything in step 4 was scored (§6, §10): the scored
  LLM of step 4 is **Groq `openai/gpt-oss-120b`**, not Gemini. Both Gemini free-tier
  models were unusable (26 requests, 2 answers; every failed request is listed in step 4's
  sixth amendment in `docs/ABLATION.md`). The rule itself is unchanged: one model per
  reported number and no fallback in scored runs; Gemini is not used as a fallback. The 2
  cached Gemini answers are kept but not used.
- 2026-12-03 — owner decision, before any step-5 call (§6): one last pre-declared DEV
  step before the final TEST run, step 5 "abstain" (declaration in `docs/ABLATION.md`).
  The verifier's answer gains a required `none_fit` field (prompt `v4`: one added
  instruction), and **auto-accept needs `none_fit` false** in addition to the step-4
  rule. The ranking is step 4's. Adoption follows §6 unchanged: step 5 is compared with
  step 4 on combined-DEV recall@5 and dropped only if the paired CI is entirely below
  zero. It adds no model and no API call over step 4, so the cost tie-break does not
  apply. One run only; the TEST half stays locked until the final run, which uses
  whichever of steps 4 and 5 is adopted.
- 2026-12-05 — owner decisions, after step 5 was scored and before any TEST number (§4,
  §6): step 5 is adopted by the declared rule. The final TEST run scores the baseline,
  step 1b and step 5 only, each with its DEV configuration; **no step 4 on TEST**. Every
  command that reads TEST cases needs `--final-test-run` and `--reason`: `run_eval
  --split test` and, from now on, `run_eval --split all` (it contains the TEST half),
  `cache_candidates --split test` and `verify_candidates --split test`. Each TEST result
  and each cached TEST candidate file is written once and logged in
  `results/test/test-runs.log` (`verify_candidates` dry runs and partial attempts score
  nothing and are not logged). No threshold is chosen on TEST: step 5's TEST table quotes
  the DEV choice (none). The report is written and reviewed before the run, in the same
  format as DEV (`scripts/make_test_report.py`), TEST outputs stay unread until step 5 is
  scored, and **nothing is changed after the TEST numbers are seen**. The plan and exact
  commands: `docs/TEST-RUN.md`.
- 2026-12-05 — owner decisions, before any step-6 training and before any TEST number
  (§4, §5, §6, §8): **the final TEST run is on hold until step 6 is decided.** Step 6, a
  fine-tuned embedding model, is one last pre-declared step (declaration: "Pre-declared
  steps" in `docs/ABLATION.md`; the full plan in plain words: `docs/STEP6.md`). **After
  step 6 the TEST run happens once, whatever step 6 shows; no more steps.**
  1. **No DEV or TEST in training (§4).** The training data holds no NIST 800-53 v5, ISO
     27001 or CWE section, no DEV or TEST case id and no id or title of an eval case of
     those standards (`tests/test_training_leakage.py`). The training settings (epochs,
     learning rate) are chosen on a validation split of the training standards, never on
     DEV. DEV is only used to score the declared comparison. ASVS (the easy case, §3) is
     a training standard, so no ASVS row is scored with a fine-tuned model.
  2. **Gate.** Step 1b with the fine-tuned model (seed 1, the declared candidate; seeds 2
     and 3 are spread only) vs step 1b with base bge-m3, on **combined-DEV recall@10**
     with the paired 95% CI. Recall@10, not recall@5, because the verifier only re-orders
     the top 10, so retrieval recall@10 is the most any later step can reach. Only if
     the CI is entirely above zero is **step 6b** run: the step-5 verifier (prompt `v4`,
     the same model and settings) on seed 1's DEV candidates. Otherwise step 6 is not
     adopted.
  3. **Step 6b is judged by §6, unchanged:** vs step 5, the last adopted step, on
     combined-DEV recall@5 with the paired CI. It adds cost (a model trained here, whose
     weights must be stored and maintained and carry a licence question, `NOTICE.md`),
     so it is adopted only if that CI is entirely above zero.
  4. **Consequence for TEST (§4).** If step 6b is adopted, the final TEST run scores the
     baseline, step 1b and step 6b (in place of step 5), and its exact commands are added
     to `docs/TEST-RUN.md` before the run. Otherwise `docs/TEST-RUN.md` stands as
     written (baseline, step 1b, step 5). Either way the run happens once, and nothing is
     changed after the TEST numbers are seen.
  5. **Secondary metric (§5): hierarchy-aware recall@5,** declared before any TEST
     number. Reported for the step-6 DEV comparison and in the final TEST report, always
     labelled secondary; strict recall@5 stays the primary metric and the headline.
- 2026-12-07 — status note, no rule changed, before any TEST number: step 6b was scored
  on DEV and adopted by item 3 of the entry above (its paired CI vs step 5 is entirely
  above zero, `docs/ABLATION.md`). So by item 4 the final TEST run scores the baseline,
  step 1b and step 6b, and "step 5" in the first 2026-12-05 entry reads "step 6b" for the
  TEST run. Step 6b's commands were added to `docs/TEST-RUN.md` and reviewed by a fresh
  agent before any TEST command. The comparison that adopted step 6 (step 6b vs step 5)
  is DEV only: step 5 is not run on TEST.
  6. **Multiple comparisons (§8).** Every training run (the six grid points and seeds 2
     and 3) is logged in `docs/STEP6.md` ("Run log") with its validation recall@10,
     whatever the result.
