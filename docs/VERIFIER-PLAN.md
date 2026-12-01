# LLM verifier (week 2, step 4): design as built

Status (2026-12-02): **nothing is scored yet.** Both Gemini free-tier models failed:
`gemini-3.8-flash` gave 2 answers in 22 requests, and `gemini-3.6-flash` none in 4 (all
24 failures were 503/504). So the owner made Groq `openai/gpt-oss-120b` the scored model
(sixth amendment). The 2 Gemini answers stay cached and are not used. The owner's
decisions are in `docs/EVAL-RULES.md` (change log, 2026-11-30 and 2026-12-02). The exact
settings are pre-declared as **step 4** in `docs/ABLATION.md` (from
`scripts/make_ablation.py`). The declaration was amended three times on 2026-11-30
before any call (prompt `v2`; after a cold review; prompt `v3` and verdict `match` for
auto-accept), a fourth time on 2026-11-30 (operational retry), a fifth time on
2026-12-01 (`gemini-3.6-flash`, a 300 s timeout) and a sixth time on 2026-12-02 (Groq).
See "Changes from the first plan".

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
- **No ids (prompt `v3`):** no CRE id, and nothing that is only an identifier of the
  candidate, is sent. The model sees letters only. The code keeps the letter-to-topic
  mapping, maps the answer's letters back to topics, and never sends the mapping.
- **Standards' ids stripped (prompt `v3`, prompt only):** the query and every candidate
  text go through one tested pattern list (`compliance_mapper/prompt_ids.py`):
  - NIST SP 800-53 control ids (`AC-17`, `AC-2(1)`, `MP-4a`) are removed wherever they
    appear, e.g. at the start of every NIST query and of NIST titles in candidate texts;
  - lines that are only an id are dropped: NIST SP 800-63 sections (`5.1.2.2`, `A.3`),
    OWASP Proactive Controls (`C1`–`C10`), WSTG ids (`WSTG-SESS-01`, `WSTG-BUSL-$$`);
  - ASVS links to a Proactive Control (`([C7](https://owasp.org/...))`) and SSDF
    `[Formerly PW.3.1]` notes are removed.

  Titles and statements are kept word for word; a bare number is only removed when it is
  the whole line, so `TLS 1.2` or `1,000` inside a sentence stay. The dry run prints the
  ids stripped per standard and checks, for every query and candidate text, that nothing
  but ids was removed (it stops otherwise); `scripts/show_id_stripping.py` prints
  before/after examples. The index, the retriever and every earlier step are unchanged;
  "topic text v2" (stripping ids from the index) stays parked.
- **Never sent:** gold labels, any other text of the held-out standard, anything personal.
  Free-tier inputs are "used to improve our products" (Google's pricing page); only public
  OpenCRE and standard text is sent.
- **Leakage caveat:** the LLM may have seen OpenCRE's mappings or the standards in
  pre-training. The held-out index cannot control that, and hiding the ids does not
  remove it: Gemini may have seen OpenCRE data in training, so some memorization risk
  remains. The caveat is stated with the results.

## Answer and checks (`compliance_mapper/verifier.py`, pure functions)

- **Structured output:** a Pydantic `Verification` holding one judgement per shown
  candidate: its letter label (an enum A–J in the output schema), a verdict (match |
  related | no_match) and a confidence 0–1.
- **`check_judgements`:** an answer that does not judge every shown candidate exactly once
  is a **malformed answer**. The case keeps the retriever order, is never auto-accepted,
  and the number of malformed answers is reported.
- **`order_by_verdict`:** sorts by verdict (match, related, no_match); inside the
  `match` group by confidence (seventh amendment); then by retriever rank, so related
  and no_match keep the retriever's order; candidates 11–50 follow in retriever order. Re-ordering only the
  top 10 can reach at most step 1b's recall@10, which the dry run prints as the ceiling.
- **Result files keep that final order.** Each case's candidates are written in the
  verified order above, and recall is scored on that order. (The first implementation
  re-sorted them by raw confidence when scoring.)
- **Auto-accept, precision, coverage:** per case, the top-1 after verification is
  auto-accepted only if its verdict is `match` AND its confidence ≥ threshold (a
  confident `no_match` or `related` is never auto-accepted); it counts as correct if it
  is in that case's gold set.
  - **Precision** = correct auto-accepted cases / auto-accepted cases, with its **95%
    Wilson score interval**. Not the percentile bootstrap: when a few accepted cases are
    all correct (e.g. 3 of 3), every resample is 1.0, the bootstrap CI collapses to
    [1.0, 1.0], and a threshold with tiny coverage would pass.
  - **Coverage** = auto-accepted cases / all 254 DEV cases.
  - Malformed answers count as not accepted, and their number is reported.
- **Threshold:** grid t ∈ {0.5, 0.6, 0.7, 0.8, 0.9}. **t = the lowest value whose
  precision on combined DEV has a 95% Wilson CI lower bound ≥ 0.70**, with coverage
  shown next to it. If no t reaches 0.70, the threshold is reported as none, and the target is not
  lowered.
- **Optimism:** the threshold is chosen and measured on the same DEV cases, so DEV
  precision at the chosen threshold is optimistic. The locked TEST half, scored once at
  the end of the project, gives the honest number.

## Calls (`compliance_mapper/llm_client.py`, the only file that uses LangChain)

- **Model:** Groq `openai/gpt-oss-120b` (sixth amendment, 2026-12-02; not deprecated on
  Groq's deprecations page, checked 2026-12-02), with **no fallback** in scored runs.
  `langchain-groq` 1.2.1 and `groq` 1.7.0, locked in `uv.lock`. Before it:
  `gemini-3.8-flash`, then `gemini-3.6-flash` (fifth amendment); both failed on the free
  tier.
- **Groq settings** (each in the cache key, `llm_client.settings_for`):
  - temperature 0, which `langchain-groq` sends as 1e-8 (the records store 1e-8);
  - reasoning effort not sent: Groq's default (its docs list low/medium/high for GPT-OSS
    but do not state the default);
  - output capped at **4,000 tokens** (`GROQ_MAX_TOKENS`; Groq's default is 1,024), so one
    runaway answer cannot use up the minute's token budget. An answer cut off by the cap
    (finish reason `length`) counts as malformed (`llm_client.truncation_error`);
  - structured output in Groq's **strict JSON-schema mode** (constrained decoding, so the
    reply always matches the schema). The Pydantic schema is unchanged; `langchain-groq`
    adds `additionalProperties: false`.
- **Gemini, kept for reference:** `gemini-3.6-flash` takes no temperature (fixed
  sampling: `langchain-google-genai` 4.5.3 removes it from requests), so none is sent
  and its records store `"temperature": null`; `gemini-3.8-flash` gets 0.
- **Timeout: 300 s** per request (fifth amendment; it was 120 s). For Gemini, google-genai
  also sends it to the server as the request's deadline ("504 DEADLINE_EXCEEDED"). Not
  part of the cache key: it changes no prompt and no answer.
- **One provider in scored runs:** `scripts.verify_candidates` has no `--provider`
  option; `SCORED_PROVIDER` is `"groq"` (it was `"gemini"` before the sixth amendment).
- **Exactly one request per call:** the Groq client is built with `max_retries=0` (the
  groq SDK counts retries after the first request). The Gemini client was built with
  `max_retries=1`: in `langchain-google-genai` that means one request in total.
- **Rate limits and pacing (Groq):** Groq's rate-limits page (checked 2026-12-02) lists
  30 requests/min, 1K requests/day, 8K tokens/min and 200K tokens/day for this model (the
  organization's limits page is exact). Calls are at least 6 s apart and, after each
  answer, wait 60 s × its total tokens / (0.9 × 8,000) (`token_pause`), so on average at
  most 90% of the per-minute token limit is used.
- **Locked backend:** a real run refuses to start, before reading the key or building
  the client, if any of these is set in the shell: `GOOGLE_GENAI_USE_VERTEXAI`,
  `GOOGLE_GENAI_USE_ENTERPRISE`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`,
  `GOOGLE_GEMINI_BASE_URL`, `GOOGLE_GENAI_API_VERSION`, `LANGSMITH_GATEWAY`,
  `LANGSMITH_TRACING`, `LANGSMITH_TRACING_V2`, `LANGCHAIN_TRACING`,
  `LANGCHAIN_TRACING_V2`, and (sixth amendment) `GROQ_BASE_URL`, `GROQ_CUSTOM_HEADERS`,
  `GROQ_API_BASE`, `GROQ_PROXY` (`llm_client.BLOCKED_ENV_VARS`). So the shell cannot
  switch the backend or the endpoint, add headers or a proxy, or send the prompts to
  LangSmith. For Gemini this refusal is the guard: the client is also built with
  `vertexai=False`, but that alone does NOT stop the switch, because the inner
  google-genai client reads `GOOGLE_GENAI_USE_VERTEXAI` itself (checked offline on
  4.5.3 / 3.6.1; a test pins it).
- **Cache:** every answer is cached under `data/processed/llm_cache/<provider>/<model>/`
  (gitignored), with the response metadata and the sha256 of the prompt. The key is made
  of:
  - the provider and model;
  - a hash of the prompt template (fixed wording + prompt version + output schema + id
    patterns);
  - a hash of the full rendered prompt;
  - the candidate list in shown order (stored on disk only, never sent);
  - the settings (temperature, K; for Groq also the output cap, reasoning effort and
    strict mode).

  So any prompt change forces new calls; an old answer is never reused for a new prompt.
- **Exact call count:** a full run from an empty cache needs exactly 254 answered calls
  (the dry run's count); `--max-calls` counts answers received.
- **Failed requests (operational, fourth amendment):**
  - a temporary server error (**503 or 504**) is retried for the same case, up to 3
    times, after about 30, 60 and 120 s (±10% random jitter);
  - a **429** for a per-minute limit is retried the same way, after its `retry-after`
    time (sixth amendment); a 429 for a per-day limit, or one that names no limit,
    **stops the run at once** and the stop message gives the `retry-after` time;
  - any other 4xx, or an error without a status code, **stops the run at once**;
  - a run also stops if its total requests reach **max-calls + 10** (hard cap);
  - every failed request is listed in the run summary (time, code, case).

  A failed request may count against the quota; an unanswered case is retried by the
  next run, and answered cases are reused from the cache. So total requests = 254
  answered calls + every failed request, each one listed. Prompts, scoring and the 254
  answered calls are unchanged by this.
- **Commands:**
  - `--dry-run`: prints the call count, prompt sizes and the ceiling; makes no call.
  - `--max-calls N` (required for a real run): at most N calls. `--max-calls 1` is the
    smoke test; its answer is cached and reused by the full run.
  - `--pause-seconds` (default 6; the minimum gap, `token_pause` can make it longer) and
    `--stop-at HH:MM`.
- **Results are written once,** only when all 254 cases have answers, and only after all
  three standards and the threshold report are computed: one result file per standard,
  dev-trials.log lines, and the threshold table
  (`results/w2_dev_s4_verify-openai-gpt-oss-120b_threshold.json`, shown in ABLATION.md).
  The script refuses to re-score if step-4 results already exist, so dev-trials.log gets
  no duplicate lines.

## API keys

| variable in `.env` | what |
|---|---|
| `GEMINI_API_KEY` | key from the NEW Google AI Studio project made for this repo only |
| `GROQ_API_KEY` | the Groq key (the scored model since the sixth amendment) |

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
- **Auto-accept: verdict `match` AND confidence ≥ threshold.** The `v2` amendment had
  dropped the verdict condition; the owner corrected it before any call, because a
  confident "no match" must never be auto-accepted (EVAL-RULES change log).
- **Fuller cache key.** It now covers the prompt template, the full rendered prompt, the
  shown candidate list and the settings (see "Calls"), so a prompt change can never reuse
  an old answer.
- **No retry on an invalid answer.** At temperature 0 the same prompt would very likely give
  the same answer, and it would make the call count inexact. Invalid answers count as
  malformed answers. (`gemini-3.6-flash` takes no temperature, so a retry might answer
  differently; it is still not retried, so every case gets exactly one answer.)
- **No automatic back-off on a rate limit.** A 429 stops the run, which resumes from the
  cache; only 503/504 are retried (fourth amendment).
- **Groq temperature:** `langchain-groq` 1.2.1 replaces temperature 0 with 1e-8 (seen in a
  test). This doesn't matter for scored runs, which don't use Groq.

Second amendment, 2026-11-30, after a cold review and before any API call:

- **(A) Final order in the result files.** Results are written in the verified order
  (verdict, then confidence, then retriever rank; since the seventh amendment,
  confidence only inside `match`). The scorer used to re-sort by raw confidence.
- **(B) Locked backend.** A real run refuses to start if a shell variable could switch
  the backend or the endpoint, or turn on LangSmith (the list is under "Calls"). That
  refusal is the guard; `vertexai=False` is also set but is not enough on its own.
- **(C) One request per call.** `max_retries=1` (in `langchain-google-genai`, 0 would
  mean 5 retries); `google-genai` pinned at 3.6.1.
- **(D) Wilson CI for precision.** A percentile bootstrap over a few accepted cases that
  are all correct collapses to [1.0, 1.0] and would let a threshold with tiny coverage
  pass.
- **(E) Results written once.** Only after all three standards and the threshold report
  are computed; no re-scoring if step-4 results exist (no duplicate dev-trials.log
  lines).
- **(F) Failed requests are counted.** A stopped run reports its answered calls and failed
  requests; total requests = 254 answered calls + every failed request (with the fourth
  amendment, 503/504 are retried and each failed request is listed).
- **(G) Gemini only.** `--provider` is removed; labels are an enum A–J in the output
  schema; cache records also keep the response metadata and the prompt's sha256.
- **Third amendment (owner):** prompt `v3` strips standards' section and control ids from
  the query and candidate texts (prompt only; see "What is sent"), and auto-accept needs
  verdict `match` AND confidence ≥ threshold.
- **Fourth amendment (owner, operational):** the smoke request got "503 UNAVAILABLE: high
  demand" twice (no answer received). 503/504 are now retried up to 3 times per case
  (about 30/60/120 s), 429 and other errors still stop at once, total requests are capped
  at max-calls + 10, and failed requests are listed. No prompt, score or answered-call
  count changes.
- **Fifth amendment (owner, 2026-12-01, before anything was scored):** the scored model
  is `gemini-3.6-flash` instead of `gemini-3.8-flash`, which gave 2 answers in 22
  requests on the free tier from 30 Nov to 1 Dec (15 × 503, 5 × 504; every failure, with
  time and code, is listed in the step-4 declaration in ABLATION.md). The 2 answers were
  seen but nothing was scored; they stay cached and are not used, because every reported
  number comes from one model. Same amendment, operational: the timeout is 300 s instead
  of 120 s (each 504 came about 120 s after its request). A smoke call on
  `gemini-3.6-flash` goes first, and the full run starts only if
  `scripts.show_cached_answer --check` passes: the prompt's sha256 matches the stored
  one, the answer is well-formed, all 10 letters are judged exactly once, and no id is
  left in the prompt. A run stopped by 503/504s or the request cap is resumed after 15
  minutes, at most 6 times; a 429 stops it until the daily reset (13:30 IST). Found while
  switching, before any `gemini-3.6-flash` call: it takes no temperature (fixed sampling,
  see "Calls"), so none is sent and the records say so (accepted by the owner).
- **Sixth amendment (owner, 2026-12-02, before anything was scored):** the scored model
  is Groq `openai/gpt-oss-120b`. `gemini-3.6-flash` also failed its smoke call (4
  requests: 3 × 503, then a 504 at the 300 s deadline), so Gemini gave 2 answers in 26
  requests in all. Prompt `v3`, the schema and the scoring are unchanged; the Gemini
  answers stay cached and unused. New: the Groq settings, pacing and 429 rule under
  "Calls" (temperature 0 sent as 1e-8, reasoning effort Groq's default, a 4,000-token
  output cap with a cut-off answer counted as malformed, strict JSON-schema mode; calls
  spaced by the tokens each answer used; a per-minute 429 retried after `retry-after`, a
  per-day 429 stops the run until `retry-after`), and four more blocked shell variables.
  Smoke call, `scripts.show_cached_answer --check`, then STOP for the owner's review.
- **Seventh amendment (owner, 2026-12-02, after the Groq smoke answer, before any
  further call):** inside the verdict order (match, related, no_match), confidence orders
  only the `match` group; `related` and `no_match` keep step 1b's retriever order. The
  smoke answer showed that `openai/gpt-oss-120b` reads confidence as how sure it is of its
  own verdict (eight `no_match` at 0.85–0.95, "surely not"), so sorting `no_match` by
  confidence would put the surest misses first; for `match` both readings agree. Prompt,
  schema, cache and the auto-accept rule are unchanged. Tested on the smoke answer
  (`tests/test_verifier.py::test_groq_smoke_answer_no_match_keeps_retriever_order`).
- **Example of the auto-accept risk:** the Groq smoke call (NIST AC-11 DEVICE LOCK,
  2026-12-02) answered `match` 0.95 for `065-782` "Ensure session timeout", while the
  gold topic `470-731` "Minimize session life" is not among step 1b's 50 candidates. So
  at any threshold up to 0.9 this case would be auto-accepted, and wrong. The threshold's
  Wilson lower bound on all of DEV is what guards against this.

**Seven declared amendments before the full run; see ABLATION.md.**

## Order of work

1. Done: decisions, implementation and tests (no network), the step-4 declaration, and a
   dry run with prompt `v1` (254 calls).
2. Done: prompt `v2`, the new auto-accept rule and the fuller cache key, with the
   declaration amended to match; the dry run again (no calls), still 254 calls.
3. Done: the second amendment after the cold review, (A)–(G) above, with the declaration
   amended to match (no calls).
4. Done: the third amendment (prompt `v3`, verdict `match` for auto-accept); the dry run
   again (no calls), still 254 calls.
5. Done: the owner confirmed the keys are in `.env`; the smoke request failed twice with
   503 (high demand), so no answer yet.
6. Done: the fourth amendment (operational retry on 503/504, request cap, failure list).
7. Done: the smoke answer on `gemini-3.8-flash` (1 Dec), reviewed by the owner; the full
   run then stopped three times on 503/504 with one more answer (2 of 254).
8. Done: the fifth amendment (model `gemini-3.6-flash`, timeout 300 s, smoke checks).
9. Done: the smoke call on `gemini-3.6-flash` got no answer (3 × 503, 1 × 504).
10. Done: the sixth amendment (Groq `openai/gpt-oss-120b`).
11. Done: the Groq smoke call (answered on the first request, 1,833 tokens, the four
    checks passed), reviewed by the owner.
12. Done: the seventh amendment (confidence orders only the `match` group).
13. The full run (`--max-calls 253`; 254 answered calls with the smoke call), in sessions
    limited by Groq's 200K tokens per day; not between 13:30 and 15:30 IST on 2 Dec.
    Then the ablation row and the threshold table, logged whatever the result.

Not pulled forward (week 3): LangGraph, the query-rewrite retry, storing the review
queue, FastAPI, LangSmith.
