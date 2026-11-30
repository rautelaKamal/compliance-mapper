# LLM verifier: plan (week 2, step 4)

Status (2026-11-30): **plan only, for the owner's review.** Nothing is implemented, no API
call has been made. The exact settings go into `docs/ABLATION.md` (as a pre-declared step,
in `scripts/make_ablation.py`) before the first scored run.

## What it does

The retriever (the configuration kept in ABLATION.md; step 1b or step 3b, the owner's
decision after step 3b) returns a ranked list. The verifier is one LLM call per query: it reads the query and the top K candidates
and judges each one. It is used for two things:

1. **Re-ordering** the top K. Judged like every step: combined DEV recall@5, paired
   bootstrap, vs the previous kept step and vs the baseline.
2. **Confidence threshold.** Decides whether a result is accepted or goes to the human
   review queue. Week 2 only measures the threshold; the queue itself is week 3.

## What it is sent (the leakage rules are unchanged)

- The query text, as in the eval: NIST title + OSCAL statement; ISO 27001 and CWE titles.
- The kept retriever's top **K = 10** candidates, read from disk (step 1b's are cached in
  `data/processed/candidates/step1b/`; step 3b's come from its saved reranker scores). Each is sent as CRE id + topic name + index text
  built with the case's standard held out (`topic_text.build_topic_text`, the same text the
  retriever and reranker saw), cut to a fixed number of characters set in the declaration.
- Never sent: gold labels, any other text from the held-out standard, anything personal.
  Only public OpenCRE/standard text leaves the machine. Free tiers may let the provider use
  inputs to improve their service.
- **Caveat that cannot be engineered away:** the LLM may have seen OpenCRE's mappings or
  the standards in pre-training. The held-out index does not control what the model
  remembers. This caveat is printed next to every verifier number, and the gain is shown
  separately for NIST dev and pool DEV.

## Output: Pydantic structured output

```python
class Judgement(BaseModel):
    cre_id: str
    verdict: Literal["match", "related", "no_match"]
    confidence: float = Field(ge=0.0, le=1.0)


class Verification(BaseModel):
    judgements: list[Judgement]
```

Our code checks each response (a pure function): every candidate id appears exactly once,
with no ids outside the list. If a response fails that check after one retry, the case
keeps the retriever order and is counted as a **verifier failure** in the result file.
Failed cases are never silently dropped.

## Re-ordering rule (pure function)

Sort the top K by verdict (match > related > no_match), then by confidence (highest
first), then by retriever rank. Candidates 11–50 stay in retriever order after them.
Because only the top 10 is re-ordered, the best possible recall@5 is the kept retriever's
recall@10 on combined DEV. The run script prints that ceiling.

## Confidence threshold

- **Accepted** if the #1 after verification has verdict `match` and confidence ≥ τ.
  Otherwise the case goes to the review queue.
- Measured on DEV for a fixed grid τ ∈ {0.5, 0.6, 0.7, 0.8, 0.9}:
  - **coverage**: the share of cases accepted;
  - **precision**: the share of accepted cases whose #1 is a gold topic, with a bootstrap CI.
- τ is chosen by a rule written into the declaration before the run: the lowest τ whose
  DEV precision CI lower bound is ≥ the owner's target. **The owner sets the target.**
- An LLM's self-reported confidence is often poorly calibrated. That is why τ is chosen
  by measured precision, not by trusting the number.

## Providers

- **Gemini** (free tier) is the primary, **Groq** (free tier) the fallback. Both run via
  LangChain (`langchain-google-genai`, `langchain-groq`) with
  `.with_structured_output(Verification)`, at temperature 0.
- **Model ids:** chosen and pinned at declaration time from the providers' current model and
  rate-limit pages (checked then, not from memory), and recorded in every result file.
- **Recommendation: a scored DEV run uses ONE provider (fallback off).** One number
  produced by a mix of two models can't be read. The fallback is still built and tested
  (with fakes) for the app path in week 3. If the owner wants the fallback on during eval
  runs, each case records which provider answered and the result file shows the count.
- **Rate limits:**
  - a fixed pause between calls, set from the published free-tier per-minute limit;
  - on HTTP 429, back off and retry a few times;
  - if a daily limit is hit, stop cleanly.
- **Caching:** every response is cached on disk (`data/processed/llm_cache/`, gitignored),
  keyed by sha256 of provider + model + prompt + schema version. A stopped run resumes
  where it left off, and a re-run makes no new calls.
- **Volume:** one call per DEV case. A `--dry-run` prints the call count and the prompt
  sizes before any call is made.

## API keys

Two new names in `.env` at the repo root (`.env` is already gitignored):

| variable | what |
|---|---|
| `GEMINI_API_KEY` | the key from the NEW Google AI Studio project made for this repo only |
| `GROQ_API_KEY` | the Groq key |

No other new variables: model ids are pinned in code and in the declaration, not in
`.env`. `.env.example` (committed) lists them with empty values, after the existing
week-1 settings (`DATABASE_URL`, `EMBED_MODEL`, `EMBED_BATCH_SIZE`). Those settings are
read from the process environment and keep working as they do now.

Rules in code, so the keys can never mix with ledger-service's:

- Keys are read **only from this repo's `.env` file**, by a small standard-library parser
  (no new dependency), never from the process environment. A `GEMINI_API_KEY` or
  `GOOGLE_API_KEY` exported in the shell for another project is ignored.
- Each key is **passed explicitly** to its client constructor. The Google client library
  can also look for keys in the environment on its own; passing the key explicitly stops
  it picking up another project's key. A test checks that the client gets the `.env` key
  even when `GOOGLE_API_KEY` / `GEMINI_API_KEY` are set to other values in the environment.
- A missing key fails loudly. Keys are never printed or logged; result files record only
  the provider and model id.

## Code (after approval)

- `compliance_mapper/verifier.py`:
  - pure functions `build_prompt`, `validate_verification`, `order_by_verdict` and
    `accepted` (the threshold);
  - one small `make_chat_model(provider, model_id, api_key)`, the only place that touches
    LangChain.
- `compliance_mapper/llm_cache.py`: cache key, read and write.
- `scripts/verify_candidates.py`: `--provider`, `--stop-at HH:MM`, `--dry-run` (no calls).
- **Dependencies:** a new optional extra `llm` (langchain-core, langchain-google-genai,
  langchain-groq, pydantic), with exact versions pinned after checking. CI installs it to
  run the tests with a fake chat model.
- **Tests** (all with fakes): prompt building, validation (missing, extra and duplicate ids),
  ordering, threshold, cache keys, key isolation. No network calls in tests or CI.

## Order of work

1. The owner reviews this plan, sets the precision target for τ, and decides on the
   fallback during eval.
2. I implement with fakes, with CI green. No calls.
3. The owner adds the two keys to `.env`.
4. `--dry-run`: call count and prompt sizes; the owner OKs them.
5. One smoke call on ONE DEV case (owner OK first), to check structured output works with
   the pinned model.
6. The step-4 declaration is written into ABLATION.md and committed: model id, K, text cut,
   prompt, ordering rule, τ rule.
7. The full DEV run and its ablation row, logged whatever the result.

Not pulled forward (week 3): LangGraph, the query-rewrite retry, storing the review
queue, FastAPI, LangSmith.
