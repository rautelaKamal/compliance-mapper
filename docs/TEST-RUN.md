# Final TEST run: the plan (declared before any TEST number exists)

Owner decision, 2026-12-05. Status: **declared, not run.** This file is committed and
reviewed before the first TEST command; it is not changed after any TEST number is seen,
except to record what happened (dated, under "Run log").

**ON HOLD (owner, 2026-12-05) until step 6 is decided** (`docs/STEP6.md`; the change log
of `docs/EVAL-RULES.md`). No command below is run before then. If step 6b is adopted,
the run scores the baseline, step 1b and step 6b in place of step 5, and step 6b's exact
commands are added to this file, and step 6b to `scripts/make_test_report.py`'s
`TEST_STEPS`, before the run (reviewed like the rest). Otherwise this plan stands as written.
Either way the run happens once, and nothing is changed after a TEST number is seen. The
report also shows the secondary hierarchy-aware recall@5 (`docs/EVAL-RULES.md` §5),
labelled secondary.

## What is run, and what is not

- **Steps:** the baseline, step 1b and step 5 (the adopted step, `docs/ABLATION.md`),
  each with exactly its DEV configuration. **No step 4 on TEST** (owner): the code refuses
  it (`scripts/verify_candidates.py`, `refuse_untested_step`).
- **Halves:** the two locked TEST halves (`docs/EVAL-RULES.md` §4): NIST 800-53 v5 test
  (150 cases) and the pool ISO 27001 test + CWE test (105 cases), as counted in
  `docs/case-counts.md`. So step 5 makes one LLM call per case: 255 calls.
- **The lock:** every command that reads TEST cases needs `--final-test-run` and a
  `--reason`: `run_eval --split test`, `run_eval --split all` (it contains the TEST half),
  `cache_candidates --split test` and `verify_candidates --split test`.
- **Once:** `run_eval` refuses to overwrite a TEST result; `cache_candidates` refuses to
  overwrite the TEST candidates; `verify_candidates` refuses to score step 5 on TEST twice.
  Doing any of them again is a deliberate act: the owner deletes the files first.
- **What is logged** in `results/test/test-runs.log`, with the reason: each `run_eval`
  TEST result (one line per run), each standard of `cache_candidates` (one line each),
  and step 5's three TEST results when they are scored (one line per standard).
  `verify_candidates` dry runs and partial attempts read the TEST cases to count and send
  them, but score nothing and log nothing. The report (`scripts/make_test_report.py`) only
  reads the written results and is regenerated each time it is run.
- **TEST numbers stay unseen until step 5 is scored:** the output of every TEST command
  goes to a file in the scratch folder, and only its exit code, its `wrote ...` line and
  (for `cache_candidates`) its `top-10 differs ...` line are read. Nobody opens a TEST
  result or `results/test/test-runs.log` before the report is generated. The checks
  below print counts and setting names only, never a metric.
- **No changes after seeing TEST numbers** (owner): no setting, prompt, threshold, code
  or report text is changed once a TEST number is seen. The report script is written and
  reviewed before the run. If a command crashes mid-run, the only allowed fix is one that
  lets the declared run finish as declared; it is recorded under "Run log" with its date,
  and the owner is told.
- **No threshold is chosen on TEST:** step 5's auto-accept table on TEST quotes the
  threshold chosen on DEV (none: no threshold reached the target), and shows the grid for
  reference only.

## Commands, in order

One heavy job at a time (each `run_eval` and `cache_candidates` loads bge-m3, about
2 GB). The Mac stays on the charger with the lid open, under `caffeinate -is`. Every
command uses the same reason, and its output goes to the scratch folder `$SCR`:

```bash
REASON="final TEST run (owner 2026-12-05): baseline, step 1b, step 5 with the DEV configuration"
SCR=<a scratch folder outside the repo>
: "${SCR:?set SCR to a scratch folder first}"
```

**0. Preflight (no TEST data read).**
- `results/test/` does not exist; the working tree is clean and pushed; Postgres is up.
- No live service is running: no API on port 8000, no UI on port 3000, no MCP server, and
  `docker compose --profile api` is down. Live traffic would share Groq's daily tokens
  with step 5 (`docs/DEPLOY.md` D7) and load a second bge-m3 into the 8 GB of memory.
- The step-5 DEV cache is intact: `uv run python -m scripts.verify_candidates --step 5
  --dry-run` needs 0 calls.
- DEV still reproduces. Re-run the baseline and step 1b on NIST DEV into `$SCR` (so no
  repo file and no `dev-trials.log` is touched) and compare their top-10 lists with the
  committed DEV results; both must report 0 cases with a different top 10:

```bash
uv run python -m scripts.run_eval --standard "NIST 800-53 v5" --run-name repro_baseline_nist --backend db --embedder bge-m3 --method dense --query-text title+statement --split dev --results-dir "$SCR" > "$SCR/repro_baseline.txt" 2>&1
uv run python -m scripts.check_test_setup rankings "$SCR/repro_baseline_nist.json" results/w2_dev_baseline_nist_title-statement.json
uv run python -m scripts.run_eval --standard "NIST 800-53 v5" --run-name repro_s1b_nist --backend db --embedder bge-m3 --method hybrid --rrf-k 60 --depth 50 --fts-normalization 1 --fulltext-query title --query-text title+statement --split dev --results-dir "$SCR" > "$SCR/repro_s1b.txt" 2>&1
uv run python -m scripts.check_test_setup rankings "$SCR/repro_s1b_nist.json" results/w2_dev_s1b_hybrid-rrf60-fts-title_nist.json
```

  Anything other than 0: stop before any TEST command and report to the owner.

**1. Baseline** (dense bge-m3; NIST query = title + OSCAL statement):

```bash
uv run python -m scripts.run_eval --standard "NIST 800-53 v5" --run-name w2_test_baseline_nist_title-statement --backend db --embedder bge-m3 --method dense --query-text title+statement --split test --final-test-run --reason "$REASON" > "$SCR/t1.txt" 2>&1
uv run python -m scripts.run_eval --standard "ISO 27001" --run-name w2_test_baseline_iso-27001 --backend db --embedder bge-m3 --method dense --query-text section --split test --final-test-run --reason "$REASON" > "$SCR/t2.txt" 2>&1
uv run python -m scripts.run_eval --standard "CWE" --run-name w2_test_baseline_cwe --backend db --embedder bge-m3 --method dense --query-text section --split test --final-test-run --reason "$REASON" > "$SCR/t3.txt" 2>&1
```

**2. Step 1b** (RRF k=60, depth 50, full-text on the title only, normalization 1):

```bash
uv run python -m scripts.run_eval --standard "NIST 800-53 v5" --run-name w2_test_s1b_hybrid-rrf60-fts-title_nist --backend db --embedder bge-m3 --method hybrid --rrf-k 60 --depth 50 --fts-normalization 1 --fulltext-query title --query-text title+statement --split test --final-test-run --reason "$REASON" > "$SCR/t4.txt" 2>&1
uv run python -m scripts.run_eval --standard "ISO 27001" --run-name w2_test_s1b_hybrid-rrf60-fts-title_iso-27001 --backend db --embedder bge-m3 --method hybrid --rrf-k 60 --depth 50 --fts-normalization 1 --fulltext-query title --query-text section --split test --final-test-run --reason "$REASON" > "$SCR/t5.txt" 2>&1
uv run python -m scripts.run_eval --standard "CWE" --run-name w2_test_s1b_hybrid-rrf60-fts-title_cwe --backend db --embedder bge-m3 --method hybrid --rrf-k 60 --depth 50 --fts-normalization 1 --fulltext-query title --query-text section --split test --final-test-run --reason "$REASON" > "$SCR/t6.txt" 2>&1
```

After each command: exit code 0 and one `^wrote ` line in its output file, nothing else
read. Then check that the six TEST runs have exactly their DEV runs' configuration (the
DEV `config` in `results/w2_dev_baseline_*` and `results/w2_dev_s1b_hybrid-rrf60-fts-title_*`,
split aside); it prints setting names only:

```bash
uv run python -m scripts.check_test_setup configs
```

Anything other than "same config" for all six: stop and report to the owner.

**3. Step 1b's TEST candidates for the verifier:**

```bash
uv run python -m scripts.cache_candidates --split test --final-test-run --reason "$REASON" > "$SCR/t7.txt" 2>&1
```

Read only these lines: `grep "top-10 differs" "$SCR/t7.txt"` must show `in 0 case(s)` for
each of the three standards (the candidates are the step-1b TEST run's lists). Anything
else: stop, no LLM call, and report to the owner.

**4. Step 5's call count (no call):**

```bash
uv run python -m scripts.verify_candidates --step 5 --split test --final-test-run --reason "$REASON" --dry-run
```

Expected: 150 NIST, 47 ISO 27001 and 58 CWE TEST cases (the case ids in
`splits/nist-800-53-v5.json` and `splits/pool-iso-27001-cwe.json`), and `API calls a full
run would make: 255`. On TEST the dry run prints counts only, never a metric.

**5. Step 5 on TEST, in sessions paced by Groq's daily token limit.** Each attempt is:

```bash
uv run python -m scripts.verify_candidates --step 5 --split test --final-test-run --reason "$REASON" --max-calls N
```

The same model, prompt (`v4`), settings, pacing and stop rules as the DEV run of step 5,
and the same session handling:
- per-day 429: wait out a retry-after of at most 15 minutes and continue (fewer than 3
  attempts in a row without an answer); otherwise end the session and start the next one
  after the retry-after;
- a 503 or 504, the request cap, or a request that timed out without a status code
  (seen once in the DEV run, handled like a 504 and reported): resume after 15 minutes,
  at most 6 times per session;
- anything else: stop and report to the owner.

No smoke check: prompt `v4` answered all 254 DEV calls with 0 malformed answers. Results
are written only when every TEST case has an answer, all in `results/test/`:
- `w2_test_s5_abstain-openai-gpt-oss-120b_nist-800-53-v5.json`
- `w2_test_s5_abstain-openai-gpt-oss-120b_iso-27001.json`
- `w2_test_s5_abstain-openai-gpt-oss-120b_cwe.json`
- `w2_test_s5_abstain-openai-gpt-oss-120b_threshold.json` (the auto-accept and `none_fit`
  tables on combined TEST)

The three result files get one line each in `results/test/test-runs.log`; the threshold
file gets none.

**6. The report:**

```bash
uv run python -m scripts.make_test_report
```

It writes `docs/TEST-RESULTS.md` and the README's "Final TEST results" block: every set
(NIST, ISO 27001, CWE, pool, combined), metric and paired difference; DEV next to TEST;
step 5's auto-accept and `none_fit` tables on TEST; the diagnostics of `docs/ABLATION.md`;
and the week-1 check of the baseline's NIST rankings. Then `results/test/`, the report and
the README are committed and pushed.

## After the run (owner, 2026-12-05)

Only after the TEST run is reported: the live service switches from step 4's prompt to
step 5's (`v4`) and shows `none_fit` to reviewers as a warning badge. Nothing in the live
service changes before then.

## Run log

Dated entries only, written while the run happens. A case id copied here goes through
`compliance_mapper.restricted.public_id` first: one ISO 27001 TEST case id carries a
section title (the accepted `5.10` exception, CLAUDE.md), and no ISO 27001, CCM or ETSI
section text goes into a tracked file.

Nothing run yet.
