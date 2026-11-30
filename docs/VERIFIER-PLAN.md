# LLM verifier (week 2, step 4): design as built

Status (2026-11-30): **implemented and tested with fakes; no API call has been made.**
The owner's decisions are in `docs/EVAL-RULES.md` (change log, 2026-11-30). The exact
settings are pre-declared as **step 4** in `docs/ABLATION.md` (from
`scripts/make_ablation.py`) before any real run. The first real run waits for the owner
to confirm the keys are in `.env`.

## What it does

The retriever is **step 1b**, the last adopted step (step 3b was kept but not adopted:
equal on combined DEV, costlier). The verifier makes one LLM call per DEV case: it reads
the query and step 1b's top K = 10 candidates and judges each one. It is used for two
things:

1. **Re-ordering** the top 10. Judged like every step: combined DEV recall@5 with a paired
   bootstrap, vs step 1b and vs the baseline. It adds one API call per query, so a tie is
   not adopted.
2. **Confidence threshold.** It decides whether a result is auto-accepted or sent to human
   review. Week 2 measures the threshold; the review queue itself is week 3.

## What is sent (the leakage rules are unchanged)

- **The query**, as in the eval: NIST title + OSCAL statement; ISO 27001 and CWE titles.
- **The candidates:** step 1b's top 10, from the cached candidates
  (`data/processed/candidates/step1b/`, the lists step 3 also used). Each is shown as
  id + name + "linked text", which is the topic's index text with the case's standard
  held out. That text is already capped at 2,000 characters by `topic_text`, and is not
  cut further.
- **Never sent:** gold labels, any other text of the held-out standard, anything personal.
  Free-tier inputs are "used to improve our products" (Google's pricing page); only public
  OpenCRE and standard text is sent.
- **Leakage caveat:** the LLM may have seen OpenCRE's mappings or the standards in
  pre-training. The held-out index cannot control that, so the caveat is stated with the
  results.

## Answer and checks (`compliance_mapper/verifier.py`, pure functions)

- **Structured output:** a Pydantic `Verification` holding one `Judgement {cre_id,
  verdict: match | related | no_match, confidence 0–1}` per candidate.
- **`check_judgements`:** every candidate must be judged exactly once, with no other ids.
  Otherwise the case is a **verifier failure**: it keeps the retriever order, is never
  auto-accepted, and is counted in the results.
- **`order_by_verdict`:** sorts by verdict (match, related, no_match), then confidence,
  then retriever rank; candidates 11–50 follow in retriever order. Re-ordering only the
  top 10 can reach at most step 1b's recall@10, which the dry run prints as the ceiling.
- **Threshold:** auto-accept if the #1 is `match` with confidence ≥ t. Grid
  t ∈ {0.5, 0.6, 0.7, 0.8, 0.9}. **t = the lowest value whose auto-accept precision on
  combined DEV has a 95% CI lower bound ≥ 0.70** (precision CI: percentile bootstrap over
  the accepted cases). Coverage (auto-accepted vs sent to review) is always shown. If no
  t reaches 0.70, that is the result, and the target is not lowered.

## Calls (`compliance_mapper/llm_client.py`, the only file that uses LangChain)

- **Model:** `gemini-3.8-flash` (listed as Stable, and free of charge on the free tier,
  checked 2026-11-30), with temperature 0 and **no fallback** in scored runs. Groq
  (`openai/gpt-oss-120b`) is built for the live API later and not used in scored runs.
- **Client retries are off** (`max_retries=0`), so every request is one call.
- **Cache:** every answer is cached at `data/processed/llm_cache/<provider>/<model>/`
  (gitignored), keyed by sha256 of provider + model + prompt + prompt version.
- **Exact call count:** the run stops at the first API error and resumes from the cache,
  so a run makes at most one call per uncached case. That makes the dry run's count
  exact.
- **Commands:**
  - `--dry-run`: prints the call count, prompt sizes and the ceiling; makes no call.
  - `--max-calls N` (required for a real run): at most N calls. `--max-calls 1` is the
    smoke test; its answer is cached and reused by the full run.
  - `--pause-seconds` (default 6) and `--stop-at HH:MM`.
- **Results** are written only when all 254 cases have answers: one result file per
  standard, dev-trials.log lines, and the threshold table
  (`results/w2_dev_s4_verify-gemini-3.8-flash_threshold.json`, shown in ABLATION.md).

## API keys

| variable in `.env` | what |
|---|---|
| `GEMINI_API_KEY` | key from the NEW Google AI Studio project made for this repo only |
| `GROQ_API_KEY` | the Groq key (not used in scored runs) |

- **Read only from this repo's `.env` file** (`compliance_mapper/env_file.py`), never from
  the process environment, so a `GOOGLE_API_KEY` or `GEMINI_API_KEY` exported in the
  shell for another project is never used.
- **Passed explicitly** to the client. The Google client would otherwise check
  `GOOGLE_API_KEY` first, then `GEMINI_API_KEY`. A test sets both, plus `GROQ_API_KEY`, in
  the environment and checks that each client still gets the key from `.env`.
- A missing key fails loudly. Keys are never printed: an API error message has the key
  replaced by `[key]`.

## Changes from the first plan (2026-11-30)

- **No retry on an invalid answer.** At temperature 0 the same prompt would very likely give
  the same answer, and it would make the call count inexact. Invalid answers count as
  verifier failures.
- **No automatic back-off on a rate limit.** The run stops and resumes from the cache, which
  keeps the number of calls exact.
- **Groq temperature:** `langchain-groq` 1.2.1 replaces temperature 0 with 1e-8 (seen in a
  test). This doesn't matter for scored runs, which don't use Groq.

## Order of work

1. Done: decisions, implementation and tests (no network), the step-4 declaration, and a
   dry run (254 calls).
2. The owner confirms the keys are in `.env` (after the ledger eval).
3. Smoke test: `--max-calls 1`.
4. The full run: `--max-calls 254`. Then the ablation row and the threshold table, logged
   whatever the result.

Not pulled forward (week 3): LangGraph, the query-rewrite retry, storing the review
queue, FastAPI, LangSmith.
