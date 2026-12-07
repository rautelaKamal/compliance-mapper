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
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any

from compliance_mapper import config
from compliance_mapper.bootstrap import bootstrap_ci, paired_bootstrap, per_case_scores, verdict
from compliance_mapper.diagnostics import is_policy_case
from compliance_mapper.pooling import pool_results
from compliance_mapper.records import read_topics
from compliance_mapper.splits import section_id_of
from compliance_mapper.verifier import NONE_FIT_RULE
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
        "step 1b + LLM verifier (Groq openai/gpt-oss-120b) re-orders the top 10 (pre-declared)",
        "LLM verifier on the last ADOPTED step, **step 1b** (step 3b was kept but not "
        "adopted). Amended on 2026-11-30, before any API call: prompt `v1` -> `v2` (letter "
        "labels, no ids), auto-accept without a verdict condition, and a cache key that "
        "covers the whole prompt. Amended a second time on 2026-11-30, still before any API "
        "call, after a cold review: result files in the final verified order, a locked "
        "backend, exactly one request per call, a Wilson CI for precision, results written "
        "once, failed requests counted, and Gemini only (all below). Amended a third time on "
        "2026-11-30, still before any API call, by the owner: prompt `v3` strips standards' "
        "section and control ids from the query and the candidate texts (prompt only), and "
        "auto-accept needs the verdict `match`. Amended a fourth time on 2026-11-30, by the "
        "owner, operational only (after the smoke request got two '503 UNAVAILABLE: high "
        "demand' replies, no answer received): a request that fails with a temporary server "
        "error (503 or 504) is retried for the same case, up to 3 times, after about 30, 60 "
        "and 120 s (each +-10% random jitter); a 429 rate limit, any other 4xx, or an error "
        "without a status code stops the run at once; `--max-calls` counts answers received, "
        "and a run also stops if its total requests reach max-calls + 10; every failed "
        "request is listed in the run summary (time, code, case). This does not touch the "
        "prompts, the scoring or the 254 answered calls. **Amended a fifth time on "
        "2026-12-01, by the owner, before anything was scored: the scored model is switched "
        "from `gemini-3.8-flash` to `gemini-3.6-flash`,** because gemini-3.8-flash was "
        "unusable on the free tier: 2 answers out of 22 requests from 2026-11-30 to "
        "2026-12-01. The 20 failed requests (IST; code): 30 Nov, smoke: about 17:49 503 and "
        "about 17:52 503 (that version of the script did not print request times), 20:21:04 "
        "503, 20:21:36 503, 20:22:37 503, 20:24:54 503; 1 Dec, smoke: 16:55:17 503, 16:55:50 "
        "503, then the smoke answer (AC-11); 1 Dec, full run, attempt 1: 17:03:50 504, "
        "17:04:23 503, 17:05:24 503, 17:07:25 503; attempt 2 (after one answer, AC-14): "
        "17:20:39 504, 17:21:26 503, 17:24:32 504, 17:28:01 503; attempt 3: 17:38:20 503, "
        "17:40:43 504, 17:43:23 503, 17:47:16 504 (15 x 503 'high demand', 5 x 504 "
        "'deadline exceeded'). The 2 answers were seen but nothing was scored; they stay in "
        "the cache (`data/processed/llm_cache/gemini/gemini-3.8-flash/`) and are not used: "
        "every reported number comes from one model, so all 254 DEV cases are called on "
        "gemini-3.6-flash. Same amendment, operational: the request timeout is raised from "
        "120 s to **300 s** (google-genai also sends it to the server as the request's "
        "deadline, and each of the five 504s came about 120 s after its request); like the "
        "retries, it is not part of the cache key and changes no prompt and no scoring. "
        "Found while switching, before any gemini-3.6-flash call: temperature 0 cannot be "
        "set on gemini-3.6-flash. `langchain-google-genai` 4.5.3 lists it among the models "
        "that 'use fixed sampling defaults and ignore custom sampling parameters' and removes"
        " temperature, top_k and top_p from requests to it, so the client sends no "
        "temperature for it and the cache key and records store temperature None (none "
        "sent); gemini-3.8-flash and Groq still get temperature 0. A re-run can therefore "
        "give different answers; the scored numbers come from the cached answers. A "
        "smoke call on gemini-3.6-flash goes first; the full run starts only if its answer "
        "passes four automated checks (`scripts.show_cached_answer --check`: the prompt's "
        "sha256 matches the one stored with the answer, the answer is well-formed, all 10 "
        "letters were shown and each judged exactly once, no id is left in the prompt). A run"
        " stopped by 503/504s or the request cap is resumed from the cache after 15 minutes, "
        "at most 6 times; a 429 stops it until the daily reset. The owner accepted the "
        "no-temperature finding on 2026-12-01. **Amended a sixth time on 2026-12-02, by the "
        "owner, before anything was scored: the scored model is Groq `openai/gpt-oss-120b`,**"
        " because both Gemini free-tier models were unusable: gemini-3.8-flash gave 2 answers"
        " in 22 requests (its 20 failed requests are listed in the fifth amendment above), "
        "and gemini-3.6-flash gave no answer in 4 requests on its smoke call on 2026-12-01 "
        "(IST; code): 23:29:15 503, 23:29:49 503, 23:30:50 503, 23:37:58 504 (at the 300 s "
        "deadline). In all: 26 requests to Gemini, 2 answers, 24 failed (18 x 503, 6 x 504). "
        "Prompt `v3`, the output schema and the scoring are unchanged. The cached Gemini "
        "answers (2, from gemini-3.8-flash) are kept but not used: every reported number "
        "comes from one model. Settings: temperature 0, which `langchain-groq` 1.2.1 sends as "
        "1e-8 (so the cache key and records store 1e-8); reasoning effort not sent, so Groq's"
        " default applies (Groq's docs list low/medium/high for GPT-OSS but do not state the "
        "default); output capped at **4,000 tokens** (Groq's default cap is 1,024), so one "
        "runaway answer cannot use up the minute's token budget, and an answer cut off by the"
        " cap (finish reason `length`) counts as malformed. Structured output: Groq's "
        "JSON-schema mode with `strict: true` (constrained decoding; Groq lists "
        "openai/gpt-oss-120b as supported), with the same Pydantic schema (`langchain-groq` "
        "adds `additionalProperties: false`; Groq's docs do not say whether strict mode "
        "accepts the 0-1 `minimum`/`maximum` on the confidence, so the smoke call shows it). "
        "Rate limits: Groq's rate-limits page (checked 2026-12-02) lists 30 requests/min, 1K "
        "requests/day, 8K tokens/min and 200K tokens/day for this model, and says the "
        "organization's limits page is exact. Calls are spaced by at least 6 s and, after "
        "each answer, by 60 s x its total tokens / (0.9 x 8,000), so on average at most 90% "
        "of the per-minute token limit is used. A 429 for a per-minute limit is retried for "
        "the same case after its `retry-after` time (counted with the 503/504 retries: at "
        "most 3 per case); a 429 for a per-day limit, or one that names no limit, stops the "
        "run, which reports the answered count and the `retry-after` time and is resumed "
        "after it. A smoke call goes first, then `scripts.show_cached_answer --check`, then a"
        " STOP for the owner's review (a new provider, tested only with fakes before). The "
        "smoke call answered on the first request (1,218 input + 615 output tokens, 439 of "
        "them reasoning) and passed the four checks. **Amended a seventh time on 2026-12-02, "
        "by the owner, after the smoke answer and before any further call: inside the "
        "verdict order (match, related, no_match), confidence orders only the `match` group;"
        " `related` and `no_match` keep step 1b's retriever order.** Why: the smoke answer "
        "shows that this model reads confidence as how sure it is of its own verdict (eight "
        "`no_match` at 0.85-0.95, i.e. 'surely not'), not as the declared 'probability that "
        "an expert would link it', so sorting `no_match` by confidence would put the surest "
        "misses first; for `match` both readings agree. Prompt, schema, cache and "
        "auto-accept rule are unchanged (auto-accept already needs `match`). Example of the "
        "auto-accept risk: the Groq smoke call (NIST AC-11 DEVICE LOCK, 2026-12-02) answered "
        "`match` 0.95 for `065-782` 'Ensure session timeout', while the gold topic `470-731` "
        "'Minimize session life' is not among step 1b's 50 candidates, so at any threshold "
        "up to 0.9 this case would be "
        "auto-accepted and wrong. Seven declared amendments before the full run. For "
        "each DEV case, ONE call to **Groq `openai/gpt-oss-120b`** (not deprecated on Groq's "
        "deprecations page, checked 2026-12-02) via LangChain (`langchain-groq` 1.2.1, `groq`"
        " 1.7.0) with Pydantic structured output (`Verification`: one judgement per shown "
        "candidate, with its letter label (an enum A-J in the output schema), a verdict "
        "match|related|no_match and a confidence 0-1), in Groq's strict JSON-schema mode. "
        "Temperature 0 (sent as 1e-8), output cap 4,000 tokens, reasoning effort Groq's "
        "default. **Exactly one request per call:** the Groq client is built with "
        "`max_retries=0` (the groq SDK counts retries after the first request); timeout "
        "300 s. **One model, no fallback** (one model per reported number): "
        "`scripts.verify_candidates` has no `--provider` option (Groq only since the sixth "
        "amendment; Gemini before). The key is read only from this repo's `.env`. **Locked "
        "backend:** a real run refuses to start, before reading the key, if any of "
        "GOOGLE_GENAI_USE_VERTEXAI, GOOGLE_GENAI_USE_ENTERPRISE, GOOGLE_CLOUD_PROJECT, "
        "GOOGLE_CLOUD_LOCATION, GOOGLE_GEMINI_BASE_URL, GOOGLE_GENAI_API_VERSION, "
        "LANGSMITH_GATEWAY, LANGSMITH_TRACING, LANGSMITH_TRACING_V2, LANGCHAIN_TRACING, "
        "LANGCHAIN_TRACING_V2, GROQ_BASE_URL, GROQ_CUSTOM_HEADERS, GROQ_API_BASE or "
        "GROQ_PROXY (the last four added with the sixth amendment) is set in the shell, so "
        "the shell cannot switch the backend or the endpoint, add headers or a proxy, or "
        "send the prompts to LangSmith (for Gemini, `vertexai=False` is also set, but on its "
        "own it does not stop the switch). Input: the query (NIST title + OSCAL "
        "statement; ISO 27001 and CWE titles) and step 1b's top **K = 10** candidates in "
        "retriever order, labelled **A-J**; the prompt does not name OpenCRE. Each candidate "
        "is shown as topic text only: the topic name + the linked texts of other standards, "
        "with the case's standard held out (already capped at 2,000 characters by "
        "`topic_text`; no further cut). No CRE id, and nothing that is only an identifier of "
        "the candidate, is sent; the code maps the labels back to topics and never sends that"
        " mapping. **Ids stripped from the prompt (v3):** the query and every candidate text "
        "go through one tested pattern list (`compliance_mapper/prompt_ids.py`). NIST SP "
        "800-53 control ids (e.g. `AC-17`, `AC-2(1)`, `MP-4a`) are removed wherever they "
        "appear; lines that are only an id are dropped (NIST SP 800-63 sections such as "
        "`5.1.2.2` or `A.3`, OWASP Proactive Controls `C1`-`C10`, WSTG ids such as "
        "`WSTG-SESS-01`); ASVS links to a Proactive Control (`([C7](https://owasp.org/...))`)"
        " and SSDF `[Formerly PW.3.1]` notes are removed. Titles and statements are kept word"
        " for word: a bare number is only removed when it is the whole line, so e.g. `TLS "
        "1.2` inside a sentence stays. Prompt only: the index, the retriever and every "
        "earlier step are unchanged ('topic text v2', which would change the index, stays "
        "parked). The dry run prints the ids stripped per standard and checks, for every "
        "query and candidate text, that nothing but ids was removed (it stops otherwise); "
        "`scripts.show_id_stripping` prints before/after examples. Prompt `v3` "
        "(`compliance_mapper/verifier.py`, `build_prompt`). Order: verdict (match, related, "
        "no_match); inside `match`, confidence (seventh amendment); then retriever rank; "
        "candidates 11-50 keep their order "
        "after them; a malformed answer (defined below) keeps the retriever order. The result"
        " files list each case's candidates in this final order, and recall is scored on that"
        " order (the first implementation re-sorted them by raw confidence). Every answer is "
        "cached (`data/processed/llm_cache/`) with the response metadata and the sha256 of "
        "the prompt. The cache key is made of the model, a hash of the prompt template (fixed"
        " wording + prompt version + output schema + id patterns), a hash of the full "
        "rendered prompt, the candidate list in shown order, and the settings (temperature, "
        "K; for Groq also the output cap, reasoning effort and strict mode), so any prompt "
        "change forces new calls. A full run from an empty cache needs exactly **254 "
        "answered calls** (`scripts.verify_candidates --dry-run`), spaced as described above."
        " A 503/504 or a per-minute 429 is retried as described above; any other failed "
        "request (e.g. a per-day 429) stops the run, which reports the answered calls, the "
        "failed requests and the total;"
        " a failed request may count against the quota, and an unanswered case is retried by "
        "the next run (answered cases are reused from the cache). So total requests = 254 "
        "answered calls + every failed request, each one listed. **Results are written "
        "once:** only after all three "
        "standards and the threshold report are computed, and the script refuses to re-score "
        "if step-4 results already exist (so no duplicate lines in `results/dev-trials.log`)."
        " **Confidence threshold** (EVAL-RULES §6): per case, the top-1 after verification is"
        " auto-accepted if its verdict is `match` AND its confidence >= threshold (a "
        "confident `no_match` or `related` is never auto-accepted); it counts as correct if "
        "it is in that case's gold set. Precision = correct auto-accepted cases / "
        "auto-accepted cases, with its **95% Wilson score interval** (not the percentile "
        "bootstrap: when a few accepted cases are all correct, e.g. 3 of 3, every resample is"
        " 1.0, the bootstrap CI collapses to [1.0, 1.0], and a threshold with tiny coverage "
        "would pass). Coverage = auto-accepted cases / all 254 DEV cases. Malformed answers "
        "(that do not judge every shown candidate exactly once, or were cut off by the "
        "output cap) count as not accepted, and "
        "their number is reported. The threshold is the lowest value in {0.5, 0.6, 0.7, 0.8, "
        "0.9} whose precision on combined DEV has a 95% Wilson CI lower bound >= 0.70, with "
        "coverage reported next to it; if none reaches 0.70, the threshold is reported as "
        "none, and the target is not lowered. "
        + DEV_OPTIMISM_NOTE
        + " Judged on combined DEV vs step 1b and vs the baseline; it adds one API call per "
        "query, so a tie is not adopted. Logged whatever the result. Leakage caveat: the LLM "
        "may have seen OpenCRE's mappings or the standards in pre-training; the held-out "
        "index cannot control that, and hiding the ids does not remove it.",
        {
            NIST: "w2_dev_s4_verify-openai-gpt-oss-120b_nist-800-53-v5",
            ISO: "w2_dev_s4_verify-openai-gpt-oss-120b_iso-27001",
            CWE: "w2_dev_s4_verify-openai-gpt-oss-120b_cwe",
        },
    ),
    (
        "step 5",
        "2026-12-03",
        "step 4 + the verifier may answer that no candidate fits (none_fit); auto-accept "
        "needs none_fit false (pre-declared)",
        "**Abstain** (owner, 2026-12-03; declared and pushed before any step-5 call). "
        "Everything is as in step 4: the same candidates (step 1b's top 10), the same model "
        "(Groq `openai/gpt-oss-120b`), the same settings (temperature 0, sent as 1e-8; output "
        "cap 4,000 tokens; strict JSON schema; the provider's default reasoning effort), the "
        "same cache rules, pacing and stop rules, and the same ranking (verdict; confidence "
        "inside `match` only; then the retriever rank). Only three things change. (1) Prompt "
        f'`v4` = prompt `v3` plus ONE instruction: "{NONE_FIT_RULE}" (2) The answer schema '
        "adds one required boolean field, `none_fit` (true when no candidate fits the "
        "query); the schema keeps its title. (3) Auto-accept = `none_fit` is false AND the "
        "#1 after verification has verdict `match` AND confidence >= threshold; "
        "`none_fit` = true always goes to human review. `none_fit` does not change the "
        "ranking. **Primary question:** does any threshold in {0.5, 0.6, 0.7, 0.8, 0.9} "
        "reach a 95% Wilson lower bound >= 0.70 for auto-accept precision on combined DEV? "
        "Coverage is reported next to each threshold, and the target is not lowered. Also "
        "reported: how often `none_fit` is true when a gold topic was, and was not, among "
        "the 10 candidates (Wilson CIs), and how often it is true while the #1 is still a "
        "`match`. **Guard and adoption:** step 5 is compared with step 4, the last adopted "
        "step, on combined-DEV recall@5. If the paired CI is entirely below zero, step 5 is "
        "dropped; otherwise it is adopted. It adds no model and no API call over step 4 "
        "(the same calls, one more answer field), so the cost tie-break of EVAL-RULES §6 "
        "does not apply. One run only, logged whatever the result; the final TEST run then "
        "uses whichever of steps 4 and 5 is adopted. "
        + DEV_OPTIMISM_NOTE
        + " Same leakage caveat as step 4 (the LLM may have seen OpenCRE in pre-training).",
        {
            NIST: "w2_dev_s5_abstain-openai-gpt-oss-120b_nist-800-53-v5",
            ISO: "w2_dev_s5_abstain-openai-gpt-oss-120b_iso-27001",
            CWE: "w2_dev_s5_abstain-openai-gpt-oss-120b_cwe",
        },
    ),
    (
        "step 6",
        "2026-12-05",
        "fine-tuned bge-m3 in step 1b, then step 5's verifier on its top 10 = step 6b "
        "(pre-declared; runs only if retrieval recall@10 clearly improves)",
        "**Fine-tuned embedding model** (owner, 2026-12-05; declared before any training and "
        "before any TEST number; full plan: `docs/STEP6.md`). The last step: the final TEST "
        "run is on hold until step 6 is decided, then happens once, whatever step 6 shows; "
        "no further step is added. **Training data:** expert (`Linked To`) links only, of "
        "every standard except the eval standards NIST 800-53 v5, ISO 27001 and CWE, and "
        "except Cloud Controls Matrix and ETSI (licence: their text never leaves this "
        "machine; `compliance_mapper/restricted.py`). One pair = (a section's text -> one of "
        "its expert topics). Automatic links are not used: they are machine-made, the "
        "answer key excludes them, and some are derived through other standards' links. "
        "Pair counts per standard, the train/validation split, automatic-link counts and "
        "every leakage drop: `docs/STEP6-DATA.md` (`scripts/build_training_pairs.py`). A "
        "section whose text is only an id (no word left after "
        "`compliance_mapper.prompt_ids.strip_ids`, e.g. WSTG and Proactive Controls ids) is "
        "not used as an anchor, since it would teach id -> topic; it stays in the topic "
        "texts, as in the index. "
        "**Topic texts in training:** the index's format (`compliance_mapper/topic_text.py`),"
        " built from training-standard sections only (every NIST 800-53 v5, ISO 27001, CWE, "
        "Cloud Controls Matrix and ETSI section removed), also without the validation "
        "standards and without the anchor's own standard (as the `exclude:<X>` index does "
        "at evaluation, so the model cannot learn to match copied text). **Leakage:** no DEV "
        "or TEST case id, and no id or title of a NIST 800-53 v5, ISO 27001 or CWE eval "
        "case (titles of 4 or more words; shorter titles are generic phrases and are only "
        "counted), anywhere in the training data; a section that breaks this is dropped and "
        "listed. `tests/test_training_leakage.py` checks the committed data in CI; the ISO "
        "27001 title check needs the licence-restricted titles, so it runs locally only and "
        "skips in CI. **Model:** `BAAI/bge-m3` at revision "
        "5617a9f61b028005a4858fdac845db406aefb181 (the pinned one), fine-tuned with "
        "CachedMultipleNegativesRankingLoss (in-batch negatives plus one hard negative; "
        "batch 32, mini-batch 8 (4 if the smoke run runs out of GPU memory: the same loss "
        "in exact arithmetic, declared 2026-12-05 before any training; the manifest records "
        "which), no duplicate texts in a batch; any in-batch candidate "
        "whose topic is a gold topic of the anchor, other than the anchor's own positive, "
        "is masked out of the loss, so no gold topic is ever used as a negative), max "
        "sequence length 512, "
        "AdamW with a linear schedule and 10% warmup, fp16. **Hard negatives** are mined "
        "with the BASE model: per training pair, the highest-ranked topic in the base "
        "model's top 50 that is neither a gold topic of the section nor a direct parent or "
        "child of one (if there is none, the highest-ranked non-gold topic). **Model "
        "selection** on a held-out validation split of the TRAINING standards, never DEV: "
        "whole training standards are held out (a seeded rule picks standards totalling 13 "
        "to 17% of the training pairs, skipping standards left without pairs; the chosen "
        "ones are listed in `docs/STEP6-DATA.md`). Validation recall@10 is dense only: the "
        "model embeds each validation section and every topic text of the validation corpus "
        "(training topic texts without the validation standards), cosine similarity, top "
        "10, share of the section's gold topics found, averaged over sections. "
        "Grid, declared now: epochs {1, 2, 3} x learning rate {1e-5, 2e-5} with seed 1; "
        "pick by validation recall@10; ties go to fewer epochs, then the lower learning "
        "rate. No retraining on train + validation. **Seeds:** seed 1 (the grid's pick) is "
        "the adoption candidate; seeds 2 and 3 use the same settings and are reported as "
        "spread; the best seed is never picked. **Compute and storage:** a free Kaggle or "
        "Colab GPU notebook (`step6/train_step6.ipynb`, `step6/README.md`). Recorded per "
        "seed: package versions, seed, training-data SHA-256, base revision and the output "
        "weights' SHA-256 (`docs/STEP6.md`, run log). The weights are not in git and not "
        "published: the durable copy is a private Hugging Face Hub repo of the owner's; "
        "the private Kaggle notebook's output zips are deleted once the Hub copy is "
        "verified; the laptop holds one model at a time while it is evaluated (`data/models/`, "
        "gitignored). **DEV comparison** (free, no LLM): step 1b with each fine-tuned seed "
        "vs step 1b with base bge-m3, each held-out index re-embedded with the new model; "
        "recall@5, @10, @20, @50 and MRR with paired bootstrap CIs, per standard (NIST, ISO "
        "27001, CWE), pool and combined DEV, plus the secondary hierarchy-aware recall@5 "
        "(EVAL-RULES §5); report `docs/STEP6-RESULTS.md` (`scripts/compare_step6.py`). "
        "**Gate:** only if seed 1's combined-DEV recall@10 beats base step 1b with the "
        "paired 95% CI entirely above zero is step 6b run: the step-5 verifier (prompt "
        "`v4`, the same model and settings, one Groq run of about 2 days) on seed 1's DEV "
        "candidates, with the threshold chosen by the same EVAL-RULES §6 rule. The run "
        "names of this entry are step 6b's. **Adoption:** step 6b is compared with step 5, "
        "the last adopted step, on combined-DEV recall@5 with the paired CI (EVAL-RULES §6)."
        " It adds cost (it replaces the public bge-m3 with a model trained here, whose "
        "weights must be stored and maintained and carry a licence question, `NOTICE.md`), "
        "so it is adopted only if that CI is entirely above zero; a CI that includes zero "
        "is not adopted, one entirely below zero is dropped. If recall@10 does not clearly "
        "improve, step 6b is not run, step 6 is not adopted (recorded in "
        "`docs/STEP6-RESULTS.md`; this entry then stays 'not run yet'), and the final TEST "
        "run uses step 5. **TEST:** if step 6b is adopted, the final TEST run scores the "
        "baseline, step 1b and step 6b (in place of step 5), and its exact commands are "
        "added to `docs/TEST-RUN.md` before the run; otherwise `docs/TEST-RUN.md` stands as "
        "written. Either way the TEST run happens once, and nothing is changed after a TEST "
        "number is seen. "
        + DEV_OPTIMISM_NOTE
        + " Same leakage caveat as step 4 for the LLM (it may have seen OpenCRE in "
        "pre-training).",
        {
            NIST: "w2_dev_s6b_finetuned-abstain-openai-gpt-oss-120b_nist-800-53-v5",
            ISO: "w2_dev_s6b_finetuned-abstain-openai-gpt-oss-120b_iso-27001",
            CWE: "w2_dev_s6b_finetuned-abstain-openai-gpt-oss-120b_cwe",
        },
    ),
]
# The auto-accept threshold file of each LLM-verifier step (written by verify_candidates).
# A step's table is shown only once its file exists (step 6 has none until step 6b runs).
THRESHOLD_FILES = {
    "step 4": "w2_dev_s4_verify-openai-gpt-oss-120b_threshold.json",
    "step 5": "w2_dev_s5_abstain-openai-gpt-oss-120b_threshold.json",
    "step 6": "w2_dev_s6b_finetuned-abstain-openai-gpt-oss-120b_threshold.json",
}
THRESHOLD_FILE = THRESHOLD_FILES["step 4"]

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
# to the simpler configuration. The reason is cost, not accuracy. The rule is applied to
# every step, step 1 included (EVAL-RULES change log, 2026-11-30, cold review). Step 1b
# costs the same as step 1, so it adds cost over the baseline, which is its reference
# once step 1 is not adopted.
ADDS_COST: dict[str, str] = {
    "step 1": "adds a Postgres full-text query and the RRF fusion (latency)",
    "step 1b": "same cost as step 1: over the baseline it adds a Postgres full-text query "
    "and the RRF fusion (latency)",
    "step 3": "adds a second model (bge-reranker-base) and its latency",
    "step 3b": "adds a second model (bge-reranker-base) and its latency",
    "step 4": "adds one LLM API call per query",
    # step 5 is not listed: it makes the same calls as step 4, with the same model and
    # candidates (one more answer field), so over step 4 it adds no model and no API call.
    # step 6 (declared 2026-12-05): its row is step 6b, compared with step 5.
    "step 6": "replaces the public bge-m3 with a model trained here, whose weights must be "
    "stored and maintained and carry a licence question (NOTICE.md)",
}
NOT_ADOPTED = "kept, no difference; not adopted: equal on combined DEV, costlier"
# What a declared step without results has done so far (shown instead of "not run yet").
NOT_RUN = {
    "step 6": "step 6a's retrieval gate ran, `docs/STEP6-RESULTS.md`; step 6b not scored yet"
}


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


def adoption_chain(
    labels: Sequence[str],
    ci_vs: Callable[[str, str], tuple[float, float]],
    costly: Collection[str],
) -> list[tuple[str, str, str | None]]:
    """Decide every step, in order, against the last ADOPTED step (EVAL-RULES section 6).

    labels[0] is the baseline: adopted by definition and the first reference. For each
    later step, ci_vs(step, reference) gives the (low, high) paired 95% CI of its recall@5
    difference vs the reference, and decide() turns that into a decision ("adds cost" =
    the step is in costly). Only a "keep" becomes the next reference: a dropped or
    not-adopted step never does. Returns (step, decision, the step it was compared with),
    with None as the baseline's reference.
    """
    reference = labels[0]
    chain: list[tuple[str, str, str | None]] = [(reference, "baseline", None)]
    for label in labels[1:]:
        low, high = ci_vs(label, reference)
        decision = decide(low, high, label in costly)
        chain.append((label, decision, reference))
        if decision == "keep":
            reference = label
    return chain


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


def precision_cell(row: dict[str, Any]) -> str:
    """One grid row's precision with its 95% Wilson CI, e.g. '0.8000 [0.710, 0.870]'."""
    if row["precision"] is None:
        return "— (nothing accepted)"
    low, high = row["precision_ci"]
    return f"{row['precision']:.4f} [{low:.3f}, {high:.3f}]"


def chosen_line(report: dict[str, Any]) -> str:
    """The threshold verdict, with the chosen threshold's coverage and precision next to it.

    Coverage is always shown with the chosen threshold (EVAL-RULES section 6): a high
    precision on a handful of auto-accepted cases is not a usable threshold.
    """
    chosen = report["chosen_threshold"]
    if chosen is None:
        return (
            f"**No threshold reaches a precision CI lower bound of "
            f"{report['precision_target']}** (the target is not lowered)."
        )
    row = next(row for row in report["grid"] if row["threshold"] == chosen)
    return (
        f"**Chosen threshold: {chosen}** (coverage {row['coverage']:.4f}: {row['accepted']} "
        f"of {report['n_cases']} cases auto-accepted; precision {precision_cell(row)}, "
        "95% Wilson CI)."
    )


def none_fit_lines(table: dict[str, Any]) -> list[str]:
    """Step 5's none_fit table: how often the model said no candidate fits, by gold shown."""

    def cell(group: dict[str, Any]) -> str:
        """'0.1234 [0.080, 0.190] (12/97)', or '—' for an empty group."""
        if not group["cases"]:
            return "— (no cases)"
        low, high = group["share_ci"]
        counts = f"{group['none_fit_true']}/{group['cases']}"
        return f"{group['share']:.4f} [{low:.3f}, {high:.3f}] ({counts})"

    return [
        "How often `none_fit` was true (95% Wilson CI). A useful abstain signal is rare when a "
        "gold topic was among the 10 candidates and common when none was:",
        "",
        "| cases | none_fit true |",
        "|---|---|",
        f"| a gold topic among the 10 candidates | {cell(table['gold_in_top10'])} |",
        f"| no gold topic among the 10 candidates | {cell(table['gold_not_in_top10'])} |",
        "",
        f"`none_fit` true while the #1 is still a `match`: "
        f"{table['none_fit_true_but_top1_match']} cases. Malformed answers left out: "
        f"{table['malformed_left_out']}.",
        "",
    ]


def step5_numbers(
    step4: dict[str, Any], step5: dict[str, Any], report: dict[str, Any]
) -> dict[str, Any]:
    """The numbers behind "step 5 in plain words" (owner, 2026-12-05), from saved results.

    step4 / step5: sets_for() of each step; report: step 5's DEV threshold file.
    Differences are paired bootstraps, step 5 minus step 4.
    """
    k = step4["combined"]["config"]["k_max"]
    r1 = {
        name: paired_bootstrap(step4[name]["cases"], step5[name]["cases"], k)["recall@1"]
        for name in ("combined", "pool")
    }
    return {
        "caught": report["none_fit"]["gold_not_in_top10"],
        "false_alarms": report["none_fit"]["gold_in_top10"],
        "chosen_threshold": report["chosen_threshold"],
        "precision_target": report["precision_target"],
        "recall1_combined": r1["combined"],
        "recall1_pool": r1["pool"],
        "recall10": step5["combined"]["metrics"]["recall@10"],
    }


def step5_plain_lines(n: dict[str, Any]) -> list[str]:
    """Step 5 in plain words: what none_fit caught, what it cost, and the bottleneck.

    Pure: n comes from step5_numbers. Used in docs/ABLATION.md and the README.
    """

    def share(group: dict[str, Any]) -> str:
        """'38% (50/131)'."""
        return f"{group['share']:.0%} ({group['none_fit_true']}/{group['cases']})"

    def diff(d: dict[str, float]) -> str:
        """'-0.018 [-0.041, +0.004] (no clear difference)'; a CI below zero: clearly worse."""
        word = verdict(d["low"], d["high"])
        word = "clearly worse" if word == "worse" else word
        return f"{d['diff']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] ({word})"

    if n["chosen_threshold"] is None:
        auto = (
            "**Auto-accept: still not reached.** No threshold's precision CI lower bound "
            f"reaches {n['precision_target']}, so every mapping goes to human review."
        )
    else:
        auto = f"**Auto-accept threshold: {n['chosen_threshold']}.**"
    return [
        f"- **What `none_fit` caught:** when no gold topic was among the 10 candidates, the "
        f"verifier said that no candidate fits in {share(n['caught'])} of those cases. When "
        f"a gold topic was there, it said so in {share(n['false_alarms'])}: false alarms.",
        f"- {auto}",
        f"- **Known cost, recall@1 vs step 4:** {diff(n['recall1_pool'])} on the ISO 27001 "
        f"+ CWE pool, and {diff(n['recall1_combined'])} on combined DEV.",
        f"- **Bottleneck: retrieval.** Step 5's recall@10 on combined DEV is "
        f"{n['recall10']:.4f}. The verifier only re-orders the top 10, so a gold topic that "
        "retrieval never found cannot be recovered; improving retrieval recall@10 is future "
        "work.",
    ]


def step6_numbers(
    step5: dict[str, Any], step6: dict[str, Any], report: dict[str, Any]
) -> dict[str, Any]:
    """The numbers behind "step 6 in plain words", from saved results.

    step5 / step6: sets_for() of each step; report: step 6b's DEV threshold file.
    Differences are paired bootstraps, step 6b minus step 5 (the last adopted step before
    it), the same function as the table's Δ cells, so the combined recall@5 matches it.
    """
    k = step5["combined"]["config"]["k_max"]
    paired = {
        name: paired_bootstrap(step5[name]["cases"], step6[name]["cases"], k)
        for name in ("combined", "nist", "pool")
    }
    return {
        "recall5": {name: d["recall@5"] for name, d in paired.items()},
        "recall1": {name: d["recall@1"] for name, d in paired.items()},
        "recall10": paired["combined"]["recall@10"],
        "recall10_step5": step5["combined"]["metrics"]["recall@10"],
        "recall10_step6": step6["combined"]["metrics"]["recall@10"],
        "caught": report["none_fit"]["gold_not_in_top10"],
        "false_alarms": report["none_fit"]["gold_in_top10"],
        "chosen_threshold": report["chosen_threshold"],
        "precision_target": report["precision_target"],
    }


def step6_plain_lines(n: dict[str, Any]) -> list[str]:
    """Step 6 in plain words: the gain over step 5, where it came from, and what did not change.

    Pure: n comes from step6_numbers. Used in docs/ABLATION.md and the README.
    """

    def share(group: dict[str, Any]) -> str:
        """'38% (41/108)'."""
        return f"{group['share']:.0%} ({group['none_fit_true']}/{group['cases']})"

    def diff(d: dict[str, float]) -> str:
        """'+0.059 [+0.025, +0.097] (improvement)'; a CI below zero: clearly worse."""
        word = verdict(d["low"], d["high"])
        word = "clearly worse" if word == "worse" else word
        return f"{d['diff']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] ({word})"

    if n["chosen_threshold"] is None:
        auto = (
            "**Auto-accept: still not reached.** No threshold's precision CI lower bound "
            f"reaches {n['precision_target']}, so every mapping goes to human review."
        )
    else:
        auto = f"**Auto-accept threshold: {n['chosen_threshold']}.**"
    r5, r1 = n["recall5"], n["recall1"]
    return [
        f"- **Recall@5 vs step 5:** {diff(r5['combined'])} on combined DEV; "
        f"{diff(r5['nist'])} on NIST dev and {diff(r5['pool'])} on the ISO 27001 + CWE pool.",
        f"- **Where it comes from: retrieval.** Recall@10 on combined DEV rose from "
        f"{n['recall10_step5']:.4f} (step 5's candidates) to {n['recall10_step6']:.4f}, "
        f"{diff(n['recall10'])}; the verifier and its prompt are unchanged.",
        f"- **Recall@1 vs step 5:** {diff(r1['combined'])} on combined DEV; "
        f"{diff(r1['nist'])} on NIST dev and {diff(r1['pool'])} on the ISO 27001 + CWE pool.",
        f"- **What `none_fit` caught:** when no gold topic was among the 10 candidates, the "
        f"verifier said that no candidate fits in {share(n['caught'])} of those cases. When "
        f"a gold topic was there, it said so in {share(n['false_alarms'])}: false alarms.",
        f"- {auto}",
    ]


def threshold_sections() -> list[str]:
    """The threshold table of every LLM-verifier step that has been scored."""
    return [line for label in THRESHOLD_FILES for line in threshold_section(label)]


def threshold_section(label: str = "step 4") -> list[str]:
    """One step's confidence-threshold table (combined DEV), once its result file exists.

    Precision and coverage follow the step-4 declaration. The precision CI is the 95%
    Wilson score interval; the file's optional "precision_ci_method" is shown when present,
    so a file made with another method is visible. The optimism note is repeated because
    the threshold is chosen and measured on the same DEV cases.
    """
    path = config.RESULTS_DIR / THRESHOLD_FILES[label]
    if not path.exists():
        return []
    r = json.loads(path.read_text(encoding="utf-8"))
    n = r["n_cases"]
    method = r.get("precision_ci_method")
    abstain = "none_fit" in r
    lines = [
        f"## {label.capitalize()}: confidence threshold (combined DEV)",
        "",
        f"Rule: {r['rule']}. From `{path.name}`.",
        "",
        "Per case, the top-1 after verification is **auto-accepted** if "
        + ("`none_fit` is false AND " if abstain else "")
        + "its verdict is "
        "`match` AND its confidence >= threshold; everything else goes to human review. "
        "It is **correct** if it is in "
        "that case's gold set. **Precision** = correct auto-accepted cases / auto-accepted "
        "cases, with its 95% Wilson CI (the score interval for a proportion; a bootstrap "
        "over a few accepted cases that are all correct would collapse to a single point). "
        f"**Coverage** = auto-accepted cases / all {n} DEV cases. **Malformed answers** "
        "(that do not judge every shown candidate exactly once, or were cut off by the "
        "output cap) count as not accepted."
        + (f" CI method recorded in the file: `{method}`." if method else ""),
        "",
        "| threshold | auto-accepted | sent to review | coverage | precision [95% Wilson CI] |",
        "|---:|---:|---:|---:|---|",
    ]
    for row in r["grid"]:
        lines.append(
            f"| {row['threshold']} | {row['accepted']} | {row['sent_to_review']} "
            f"| {row['coverage']:.4f} | {precision_cell(row)} |"
        )
    lines += [
        "",
        chosen_line(r),
        f" Malformed answers: {malformed_count(r)} of {n}. Tokens reported by the "
        f"provider: {r['tokens']['input_tokens']} in, {r['tokens']['output_tokens']} out"
        + (
            f" (of which {r['tokens']['thinking_tokens']} thinking)."
            if "thinking_tokens" in r["tokens"]
            else "."
        ),
        "",
        f"**Note:** {DEV_OPTIMISM_NOTE}",
        "",
    ]
    if abstain:
        lines += none_fit_lines(r["none_fit"])
    return lines


def reranker_cost_note() -> str:
    """The reranker's measured cost, read from results/rerank_report_top50.json (step 3)."""
    path = config.RESULTS_DIR / "rerank_report_top50.json"
    if not path.exists():
        return ""
    r = json.loads(path.read_text(encoding="utf-8"))
    return (
        f" The reranker of steps 3 and 3b, measured in the step-3 run (`{path.name}`): "
        f"{r['seconds_per_query_mean']} s per "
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
    all_steps = STEPS + [(label, short, runs) for label, _date, short, _text, runs in DECLARED]
    run_steps = [(label, change, runs) for label, change, runs in all_steps if has_results(runs)]
    changes = {label: change for label, change, _runs in run_steps}
    step_sets = {label: sets_for(runs) for label, _change, runs in run_steps}
    baseline = step_sets["baseline"]

    def combined_ci(label: str, reference: str) -> tuple[float, float]:
        """Paired 95% CI of the combined-DEV recall@5 difference, step minus reference."""
        _cell, d = diff_cell(step_sets[reference]["combined"], step_sets[label]["combined"])
        return d["low"], d["high"]

    rows = []
    for label, keep, reference in adoption_chain(list(changes), combined_ci, ADDS_COST):
        sets = step_sets[label]
        if reference is None:
            vs_prev, vs_base, claim = "—", "—", "—"
            reference = label
        else:
            vs_prev, _ = diff_cell(step_sets[reference]["combined"], sets["combined"])
            vs_prev += f" (vs {reference})"
            vs_base, d_base = diff_cell(baseline["combined"], sets["combined"])
            claim = verdict(d_base["low"], d_base["high"])
        rows.append((label, changes[label], sets, vs_prev, vs_base, keep, claim, reference))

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
        "(EVAL-RULES §6 change log), and it is applied to every step, step 1 included. "
        "The Δ cell names the step each one is compared with. **Improvement** only if the "
        "CI vs the baseline is entirely above zero.",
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
        + "; ".join(
            f"{label}: {cost}" + ("" if label in step_sets else " (declared, not run yet)")
            for label, cost in ADDS_COST.items()
        )
        + "."
        + reranker_cost_note(),
    ]
    if "step 4" in step_sets and "step 5" in step_sets:
        report = json.loads(
            (config.RESULTS_DIR / THRESHOLD_FILES["step 5"]).read_text(encoding="utf-8")
        )
        numbers = step5_numbers(step_sets["step 4"], step_sets["step 5"], report)
        decision = ""
        for label, _change, _sets, _vs_prev, _vs_base, keep, _claim, _ref in rows:
            if label == "step 5":
                decision = keep
        lines += [
            "",
            "## Step 5 in plain words",
            "",
            f"Decision by the declared rule (table above): **{decision}**. Step 5 adds no "
            "model and no API call over step 4, so a kept step 5 is the adopted step, and the "
            "final TEST run uses it unless step 6 (pre-declared below; `docs/STEP6.md`) is "
            "adopted.",
            "",
            *step5_plain_lines(numbers),
        ]
    if "step 5" in step_sets and "step 6" in step_sets:
        report6 = json.loads(
            (config.RESULTS_DIR / THRESHOLD_FILES["step 6"]).read_text(encoding="utf-8")
        )
        numbers6 = step6_numbers(step_sets["step 5"], step_sets["step 6"], report6)
        decision6, reference6 = "", ""
        for label, _change, _sets, _vs_prev, _vs_base, keep, _claim, ref in rows:
            if label == "step 6":
                decision6, reference6 = keep, ref
        consequence = (
            "It adds cost (a model trained here) and its paired CI is entirely above zero, "
            "so it is adopted: the final TEST run scores the baseline, step 1b and step 6b "
            "in place of step 5 (`docs/STEP6.md`, `docs/TEST-RUN.md`)."
            if decision6 == "keep"
            else "So it is not adopted: the final TEST run uses step 5."
        )
        lines += [
            "",
            "## Step 6 in plain words",
            "",
            f"Decision by the declared rule (table above): **{decision6}**, compared with "
            f"{reference6} on combined-DEV recall@5. {consequence}",
            "",
            *step6_plain_lines(numbers6),
        ]
    lines += [
        "",
        "## Pre-declared steps",
        "",
        "Written here before they were run; the commit history shows the order. Each is "
        "kept as written on its date. Where a declaration names a different reference step "
        "than the table above, the table follows the adoption rule (EVAL-RULES §6).",
        "",
        *[
            f"- **{label}** (declared {date}; "
            f"{'run, see table above' if has_results(runs) else NOT_RUN.get(label, 'not run yet')}"
            f"): {text}"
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
        "| step | compared with | NIST dev Δ [paired CI] | pool DEV Δ [paired CI] |",
        "|---|---|---|---|",
    ]
    for label, _change, sets, *_rest, reference in rows[1:]:
        nist_d, _ = diff_cell(step_sets[reference]["nist"], sets["nist"])
        pool_d, _ = diff_cell(step_sets[reference]["pool"], sets["pool"])
        lines.append(f"| {label} | {reference} | {nist_d} | {pool_d} |")
    lines += [
        "",
        *threshold_sections(),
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
