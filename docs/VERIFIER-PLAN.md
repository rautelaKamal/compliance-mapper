# LLM verifier (week 2, step 4): design as built

Status (2026-11-30): **no API call has been made**; the code is tested with fakes only.
The owner's decisions are in `docs/EVAL-RULES.md` (change log, 2026-11-30). The exact
settings are pre-declared as **step 4** in `docs/ABLATION.md` (from
`scripts/make_ablation.py`) before any real run. Before any call, the declaration was
amended to prompt `v2` (see "Changes from the first plan"). The first real run waits for
the owner to confirm the keys are in `.env`.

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
  (`data/processed/candidates/step1b/`, the lists step 3 also used), in retriever order
  and labelled **A–J**. Each is shown as topic text only: the topic name + the linked
  texts of other standards, with the case's standard held out. That text is already
  capped at 2,000 characters by `topic_text`, and is not cut further.
- **No ids (prompt `v2`):** no CRE id, and nothing that is only an identifier of the
  candidate, is sent. The model sees letters only. The code keeps the letter-to-topic
  mapping, maps the answer's letters back to topics, and never sends the mapping.
- **Never sent:** gold labels, any other text of the held-out standard, anything personal.
  Free-tier inputs are "used to improve our products" (Google's pricing page); only public
  OpenCRE and standard text is sent.
- **Leakage caveat:** the LLM may have seen OpenCRE's mappings or the standards in
  pre-training. The held-out index cannot control that, and hiding the ids does not
  remove it: Gemini may have seen OpenCRE data in training, so some memorization risk
  remains. The caveat is stated with the results.

## Answer and checks (`compliance_mapper/verifier.py`, pure functions)

- **Structured output:** a Pydantic `Verification` holding one judgement per shown
  candidate: its letter label (A–J), a verdict (match | related | no_match) and a
  confidence 0–1.
- **`check_judgements`:** an answer that does not judge every shown candidate exactly once
  is a **malformed answer**. The case keeps the retriever order, is never auto-accepted,
  and the number of malformed answers is reported.
- **`order_by_verdict`:** sorts by verdict (match, related, no_match), then confidence,
  then retriever rank; candidates 11–50 follow in retriever order. Re-ordering only the
  top 10 can reach at most step 1b's recall@10, which the dry run prints as the ceiling.
- **Auto-accept, precision, coverage:** per case, the top-1 after verification is
  auto-accepted if its confidence ≥ threshold (there is no verdict condition); it counts
  as correct if it is in that case's gold set.
  - **Precision** = correct auto-accepted cases / auto-accepted cases, with a 95% bootstrap
    CI (percentile bootstrap over the accepted cases).
  - **Coverage** = auto-accepted cases / all 254 DEV cases.
  - Malformed answers count as not accepted, and their number is reported.
- **Threshold:** grid t ∈ {0.5, 0.6, 0.7, 0.8, 0.9}. **t = the lowest value whose
  precision on combined DEV has a 95% CI lower bound ≥ 0.70**, with coverage shown next
  to it. If no t reaches 0.70, the threshold is reported as none, and the target is not
  lowered.
- **Optimism:** the threshold is chosen and measured on the same DEV cases, so DEV
  precision at the chosen threshold is optimistic. The locked TEST half, scored once at
  the end of the project, gives the honest number.

## Calls (`compliance_mapper/llm_client.py`, the only file that uses LangChain)

- **Model:** `gemini-3.8-flash` (listed as Stable, and free of charge on the free tier,
  checked 2026-11-30), with temperature 0 and **no fallback** in scored runs. Groq
  (`openai/gpt-oss-120b`) is built for the live API later and not used in scored runs.
- **Client retries are off** (`max_retries=0`), so every request is one call.
- **Cache:** every answer is cached under `data/processed/llm_cache/<provider>/<model>/`
  (gitignored). The key is made of:
  - the provider and model;
  - a hash of the prompt template (fixed wording + prompt version + output schema);
  - a hash of the full rendered prompt;
  - the candidate list in shown order (stored on disk only, never sent);
  - the settings (temperature, K).

  So any prompt change forces new calls; an old answer is never reused for a new prompt.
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

- **Prompt `v2`, before any call.** `v1` showed each candidate's CRE id. `v2` shows
  neutral letters A–J and topic text only; the code maps letters back to topics. An id
  carries no meaning for the task, and the model could recall it from training.
- **The prompt does not name the catalogue.** `v1` began "topics of OWASP OpenCRE";
  `v2` says only "a catalogue of security topics", so the model is not invited to recall
  OpenCRE's published mappings.
- **Auto-accept has no verdict condition.** `v1` needed the #1 to be `match`; now only its
  confidence counts (confidence ≥ threshold).
- **Fuller cache key.** It now covers the prompt template, the full rendered prompt, the
  shown candidate list and the settings (see "Calls"), so a prompt change can never reuse
  an old answer.
- **No retry on an invalid answer.** At temperature 0 the same prompt would very likely give
  the same answer, and it would make the call count inexact. Invalid answers count as
  malformed answers.
- **No automatic back-off on a rate limit.** The run stops and resumes from the cache, which
  keeps the number of calls exact.
- **Groq temperature:** `langchain-groq` 1.2.1 replaces temperature 0 with 1e-8 (seen in a
  test). This doesn't matter for scored runs, which don't use Groq.

## Order of work

1. Done: decisions, implementation and tests (no network), the step-4 declaration, and a
   dry run with prompt `v1` (254 calls).
2. Done: prompt `v2`, the new auto-accept rule and the fuller cache key, with the
   declaration amended to match; the dry run again (no calls), still 254 calls.
3. The owner confirms the keys are in `.env` (after the ledger eval).
4. Smoke test: `--max-calls 1`.
5. The full run: `--max-calls 253` (254 calls in total with the smoke test). Then the
   ablation row and the threshold table, logged whatever the result.

Not pulled forward (week 3): LangGraph, the query-rewrite retry, storing the review
queue, FastAPI, LangSmith.
