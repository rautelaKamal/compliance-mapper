# Final TEST run: the plan (declared before any TEST number exists)

Owner decision, 2026-12-05. Status: **run once, scored.** Declared on 2026-12-05, run
once from 2026-12-07 to 2026-12-09 (every step's times: "Run log" below; the result
lines: `results/test/test-runs.log`), results in [`TEST-RESULTS.md`](TEST-RESULTS.md).
This file is committed and reviewed before the first TEST command; it is not changed after
any TEST number is seen, except to record what happened (dated, under "Run log"). One
exception, by owner decision on 2026-12-09: this status line, which said "declared, not
run" until then (Run log, last entry). Nothing else above "Run log" has changed since the
last commit before the run (`8d337d9`).

**Step 6 was adopted on DEV on 2026-12-07** (`docs/ABLATION.md`, "Step 6 in plain words";
`docs/STEP6.md`). As its declaration says, the run scores the baseline, step 1b and step
6b in place of step 5. Step 6b's commands below, and step 6b in
`scripts/make_test_report.py`'s `TEST_STEPS`, were added on 2026-12-07, after the adoption
and before any TEST number, and reviewed like the rest by a fresh agent before the first
TEST command. The run happens once, and nothing is changed after a TEST number is seen.
The report also shows the secondary hierarchy-aware recall@5 (`docs/EVAL-RULES.md` §5),
labelled secondary.

## What is run, and what is not

- **Steps:** the baseline, step 1b and step 6b (the adopted step: step 1b's retriever
  with the fine-tuned bge-m3 of seed 1, then step 5's verifier, prompt `v4`, on its top
  10), each with exactly its DEV configuration. **No step 4 and no step 5 on TEST**: the
  code refuses both (`scripts/verify_candidates.py`, `refuse_untested_step`).
- **Halves:** the two locked TEST halves (`docs/EVAL-RULES.md` §4): NIST 800-53 v5 test
  (150 cases) and the pool ISO 27001 test + CWE test (105 cases), as counted in
  `docs/case-counts.md`. So step 6b makes one LLM call per case: 255 calls.
- **The fine-tuned model:** seed 1's weights, downloaded again from the owner's private
  Hub repo with the read token (`scripts/fetch_step6_model.py`), every file's SHA-256
  checked against its training manifest. Its topic embeddings (the `exclude:<X>`
  variants stored under `step6-seed1` on 2026-12-06, `docs/STEP6.md` run log) are reused:
  `cache_candidates` checks, before it loads the model, that every variant exists for
  `step6-seed1` with exactly the base model's topic texts, and never falls back to other
  rows.
- **The lock:** every command that reads TEST cases needs `--final-test-run` and a
  `--reason`: `run_eval --split test`, `run_eval --split all` (it contains the TEST half),
  `cache_candidates --split test` and `verify_candidates --split test`.
- **Once:** `run_eval` refuses to overwrite a TEST result; `cache_candidates` refuses to
  overwrite step 6b's TEST candidates (`data/processed/candidates/step6-seed1-test/`, its
  own folder, so the pinned DEV candidates are never touched); `verify_candidates`
  refuses to score step 6b on TEST twice. Doing any of them again is a deliberate act:
  the owner deletes the files first.
- **What is logged** in `results/test/test-runs.log`, with the reason: each `run_eval`
  TEST result (one line per run), each standard of `cache_candidates` (one line each),
  and step 6b's three TEST results when they are scored (one line per standard).
  `verify_candidates` dry runs and partial attempts read the TEST cases to count and send
  them, but score nothing and log nothing. The report (`scripts/make_test_report.py`) only
  reads the written results and is regenerated each time it is run.
- **TEST numbers stay unseen until step 6b is scored:** the output of every TEST command
  goes to a file in the scratch folder, and only its exit code, its `wrote ...` line and
  (for `cache_candidates`) its `cases, 50 candidates each` lines are read. Nobody opens a
  TEST result, a TEST candidate file or `results/test/test-runs.log` before the report is
  generated. The checks below print counts and setting names only, never a metric.
- **No changes after seeing TEST numbers** (owner): no setting, prompt, threshold, code
  or report text is changed once a TEST number is seen. The report script is written and
  reviewed before the run. If a command crashes mid-run, the only allowed fix is one that
  lets the declared run finish as declared; it is recorded under "Run log" with its date,
  and the owner is told.
- **No threshold is chosen on TEST:** step 6b's auto-accept table on TEST quotes the
  threshold chosen on DEV (none: no threshold reached the target), and shows the grid for
  reference only.

## Commands, in order

One heavy job at a time (each `run_eval` and `cache_candidates` loads a bge-m3, about
2 GB). The Mac stays on the charger with the lid open, under `caffeinate -is`. Every
command uses the same reason, and its output goes to the scratch folder `$SCR`:

```bash
REASON="final TEST run (owner 2026-12-05; step 6 adopted on DEV 2026-12-07): baseline, step 1b, step 6b with the DEV configuration"
SCR=<a scratch folder outside the repo>
: "${SCR:?set SCR to a scratch folder first}"
```

**0. Preflight (no TEST data read).**
- `results/test/` and `data/processed/candidates/step6-seed1-test/` do not exist; the
  working tree is clean and pushed; Postgres is up.
- No live service is running: no API on port 8000, no UI on port 3000, no MCP server, and
  `docker compose --profile api` is down. Live traffic would share Groq's daily tokens
  with step 6b (`docs/DEPLOY.md` D7) and load a second bge-m3 into the 8 GB of memory.
- Seed 1 is fetched fresh and checked: if `data/models/step6-seed1/` or
  `data/models/step6-seed1.manifest.json` exists, delete both (the fetch refuses to
  overwrite them), then run `uv run python -m scripts.fetch_step6_model --seed 1`; it must
  print `all file hashes match the manifest`. (Step 3 checks the weights' SHA-256 again,
  before it reads any TEST case.)
- The step-6b DEV cache is intact: `uv run python -m scripts.verify_candidates --step 6
  --dry-run` needs 0 calls (it also checks the pinned DEV candidate files' SHA-256).
- DEV still reproduces. Re-run the baseline and step 1b on NIST DEV into `$SCR` (so no
  repo file and no `dev-trials.log` is touched) and compare their top-10 lists with the
  committed DEV results; both must report 0 cases with a different top 10:

```bash
uv run python -m scripts.run_eval --standard "NIST 800-53 v5" --run-name repro_baseline_nist --backend db --embedder bge-m3 --method dense --query-text title+statement --split dev --results-dir "$SCR" > "$SCR/repro_baseline.txt" 2>&1
uv run python -m scripts.check_test_setup rankings "$SCR/repro_baseline_nist.json" results/w2_dev_baseline_nist_title-statement.json
uv run python -m scripts.run_eval --standard "NIST 800-53 v5" --run-name repro_s1b_nist --backend db --embedder bge-m3 --method hybrid --rrf-k 60 --depth 50 --fts-normalization 1 --fulltext-query title --query-text title+statement --split dev --results-dir "$SCR" > "$SCR/repro_s1b.txt" 2>&1
uv run python -m scripts.check_test_setup rankings "$SCR/repro_s1b_nist.json" results/w2_dev_s1b_hybrid-rrf60-fts-title_nist.json
```

- Step 6b's retrieval still reproduces DEV: the downloaded seed 1 re-caches the DEV
  candidates into `$SCR`, and every case must have the same top 10 (what the verifier
  sees) as the pinned DEV candidates that step 6b was scored on:

```bash
uv run python -m scripts.cache_candidates --model-path data/models/step6-seed1 --model-name step6-seed1 --out-dir "$SCR/repro_s6" > "$SCR/repro_s6.txt" 2>&1
uv run python -m scripts.check_test_setup candidates "$SCR/repro_s6" data/processed/candidates/step6-seed1
```

  Pass = every check exits 0: both `rankings` checks report `0 with a different top 10`,
  and the `candidates` check reports `0 in only one file, 0 with a different top 10` for
  each of the three files (its top-50 count is information only). Anything else: stop
  before any TEST command and report to the owner. (Re-running the re-cache needs a new,
  empty `--out-dir`: a fine-tuned DEV re-cache never overwrites candidate files.)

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

**3. Step 6b's TEST candidates** (step 1b's retriever with seed 1, the same code and
settings as its DEV candidates):

```bash
uv run python -m scripts.cache_candidates --split test --final-test-run --reason "$REASON" --model-path data/models/step6-seed1 --model-name step6-seed1 > "$SCR/t7.txt" 2>&1
```

Read only the exit code and `grep "cases, 50 candidates each" "$SCR/t7.txt"`: 150 NIST,
47 ISO 27001 and 58 CWE cases, written to `data/processed/candidates/step6-seed1-test/`.
There is no top-10 check against a result file here (the step-1b TEST results are the
base model's); the preflight's DEV re-cache checked the model, index and code instead.
Anything else: stop, no LLM call, and report to the owner. The model folder is not needed
after this step and may be deleted (the Hub copy stays).

**4. Step 6b's call count (no call):**

```bash
uv run python -m scripts.verify_candidates --step 6 --split test --final-test-run --reason "$REASON" --dry-run
```

Expected: 150 NIST, 47 ISO 27001 and 58 CWE TEST cases (the case ids in
`splits/nist-800-53-v5.json` and `splits/pool-iso-27001-cwe.json`), and `API calls a full
run would make: 255`. Before counting, it checks that the TEST candidate folder's
`meta.json` names `step6-seed1`, the TEST split, seed 1's pinned weights, depth 50 and
RRF k 60, and that each candidate file holds exactly its TEST split's case ids, once
each, with no two cases sharing a query text. On TEST the dry run prints counts only,
never a metric.

**5. Step 6b on TEST, in sessions paced by Groq's daily token limit.** Each attempt is:

```bash
uv run python -m scripts.verify_candidates --step 6 --split test --final-test-run --reason "$REASON" --max-calls N > "$SCR/t8_<attempt>.txt" 2>&1
```

From each attempt's file read only its exit code, the per-standard counts (`... TEST
cases, ... cached, ... to call`), the count lines (`answered calls: ...`, `API calls
made this run: ...`, `... TEST cases still have no answer; results NOT written`), the
`... waiting ... s, then retry ...` lines, the `STOP after ...` message with the
`429 limit: ...; retry-after: N s` line below it (the per-day rule below needs that
value), and the failed-request lines. None of these carries a metric.
The attempt that answers the last case scores and writes every result; only after it
exits 0 with all four files written is the rest of its file read (it prints each
standard's TEST recall@5 and the TEST threshold grid): the run is scored by then, and the
report comes next.

The same model, prompt (`v4`), settings, pacing and stop rules as the DEV runs of steps
5 and 6b, and the same session handling:
- per-day 429: wait out a retry-after of at most 15 minutes and continue (fewer than 3
  attempts in a row without an answer); otherwise end the session and start the next one
  after the retry-after;
- a 503 or 504, the request cap, or a request that timed out without a status code
  (seen once in each DEV run, handled like a 504 and reported): resume after 15 minutes,
  at most 6 times per session;
- anything else: stop and report to the owner.

No smoke check: prompt `v4` answered all 254 DEV calls of step 5 and all 254 of step 6b
with 0 malformed answers. Results are written only when every TEST case has an answer,
all in `results/test/`:
- `w2_test_s6b_finetuned-abstain-openai-gpt-oss-120b_nist-800-53-v5.json`
- `w2_test_s6b_finetuned-abstain-openai-gpt-oss-120b_iso-27001.json`
- `w2_test_s6b_finetuned-abstain-openai-gpt-oss-120b_cwe.json`
- `w2_test_s6b_finetuned-abstain-openai-gpt-oss-120b_threshold.json` (the auto-accept and
  `none_fit` tables on combined TEST)

The three result files get one line each in `results/test/test-runs.log`; the threshold
file gets none.

**6. The report:**

```bash
uv run python -m scripts.make_test_report
```

It writes `docs/TEST-RESULTS.md` and the README's "Final TEST results" block: every set
(NIST, ISO 27001, CWE, pool, combined), metric and paired difference; DEV next to TEST;
step 6b's auto-accept and `none_fit` tables on TEST; the diagnostics of `docs/ABLATION.md`;
and the week-1 check of the baseline's NIST rankings. Then `results/test/`, the report and
the README are committed and pushed.

## After the run (owner, 2026-12-05)

Only after the TEST run is reported: the live service switches from step 4's prompt to
step 5's (`v4`) and shows `none_fit` to reviewers as a warning badge. Nothing in the live
service changes before then. Whether the live service also switches to the fine-tuned
model is a separate owner decision, not part of this plan (its weights are private; the
CI eval gate stays on base `BAAI/bge-m3`, CLAUDE.md).

## Run log

Dated entries only, written while the run happens. A case id copied here goes through
`compliance_mapper.restricted.public_id` first: one ISO 27001 TEST case id carries a
section title (the accepted `5.10` exception, CLAUDE.md), and no ISO 27001, CCM or ETSI
section text goes into a tracked file.

- 2026-12-07, before the run: a fresh agent re-reviewed the fixes made after the cold
  review (no blockers; its valid findings fixed in `8d337d9`), and CI passed on
  `a2cd565`, `c3f4026` and `8d337d9`. Owner's go given; `caffeinate -is` held from the
  start.
- 2026-12-07 12:36–12:43, step 0 (preflight) at `8d337d9`, passed: no `results/test/`,
  no TEST candidates, tree clean and pushed, Postgres up, no live service; seed 1 fetched
  fresh (`all file hashes match the manifest`); step 6b's DEV dry run needs 0 calls; the
  baseline and step 1b NIST DEV re-runs have 0 cases with a different top 10; seed 1's
  DEV re-cache has 0 cases in only one file and 0 with a different top 10 in all three
  files.
- 2026-12-07 12:44–12:49, steps 1–4, passed: the six baseline and step-1b TEST runs each
  exited 0 with one `wrote` line, and `check_test_setup configs` reported "same config"
  for all six; step 6b's TEST candidates were cached (150 NIST, 47 ISO 27001, 58 CWE
  cases, 50 candidates each); the dry run counted 255 calls. No TEST number was read.
- 2026-12-07 12:49, step 5 started: step 6b's Groq sessions, chained as on DEV.
- 2026-12-07 12:49 to 2026-12-09 12:03, step 5, passed: six sessions, 241 attempts, 255
  answered calls and 240 failed requests (495 requests). Every failed request was a
  per-day 429 that ended its attempt: 235 had a retry-after of at most 15 minutes and were
  waited out inside the session; 5 had a longer one (914, 933, 1025, 953 and 902 s) and
  ended sessions 1 to 5, each next session starting after its retry-after. No other
  failure: no 503 or 504, no timeout, no request cap, no in-run retry, no resume used. 0
  malformed answers. The last attempt exited 0 and wrote the four result files; the three
  step 6b lines took `results/test/test-runs.log` to 12 lines. `caffeinate` held to the
  end and no session was interrupted. No fix of any kind was needed.
- 2026-12-09 12:03, step 6: `make_test_report` exited 0 and wrote `docs/TEST-RESULTS.md`
  and the README's "Final TEST results" block. The run is scored once and complete. After
  the first TEST number was seen, nothing was changed except this run log (the header's
  status line above is left as declared, by the rule at the top of this file).
- 2026-12-09, after the run, owner decision: the status line at the top changed from
  "declared, not run" to "run once, scored", with the dates. Nothing else above this log
  changed; no TEST number, setting or result was touched.
