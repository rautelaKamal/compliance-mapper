"""Steps 4 and 5: the LLM verifier judges step 1b's top 10 for every DEV case.

Run:
  uv run python -m scripts.verify_candidates --dry-run       # NO calls: exact call count
  uv run python -m scripts.verify_candidates --max-calls N   # at most N API calls (N >= 0;
                                                             # 0 = score a full cache)
  add --step 5 for step 5 ("abstain", prompt v4); the default is step 4 (prompt v3)

How it works:
1. For each DEV case, take the cached step-1b candidates (data/processed/candidates/
   step1b/, the same lists step 3 used) and build one prompt from the query and the top
   K=10 candidates' index texts (case's standard held out), labelled "A".."J". The LLM
   never sees a topic id; the label -> id map stays in the code (and in the cache record,
   for audit).
2. Each prompt's answer is cached on disk (data/processed/llm_cache/), keyed by model,
   prompt wording/schema hash, rendered prompt, shown ids and settings. Only uncached
   cases are sent. Client retries are off and the run stops at the first API error, so a
   run makes at most one request per uncached case: the dry run's count is exact.
3. Only when EVERY case has an answer are results scored, and only when all of them are
   scored are they written: one result file per standard (re-ordered lists, scored like
   every other run), dev-trials.log lines, and the confidence-threshold table for
   combined DEV (EVAL-RULES section 6). Existing step-4 outputs are never overwritten.
One model per run, no fallback (owner, 2026-11-30): Groq openai/gpt-oss-120b since the
sixth amendment. Step 5 (owner, 2026-12-03) differs from step 4 only in its prompt (v4:
one more instruction and the none_fit answer field) and in auto-accept (none_fit must be
false); same model, settings, candidates and ranking.
"""

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from compliance_mapper import config
from compliance_mapper.eval_cases import EvalCase
from compliance_mapper.llm_cache import (
    cache_key,
    cache_path,
    read_cached,
    sha256_text,
    write_cached,
)
from compliance_mapper.llm_client import (
    MODELS,
    blocked_env_vars_set,
    sent_temperature,
    settings_for,
)
from compliance_mapper.metrics import recall_at_k
from compliance_mapper.prompt_ids import only_ids_removed, strip_ids
from compliance_mapper.records import read_jsonl
from compliance_mapper.runner import run_eval, write_result
from compliance_mapper.verifier import (
    LABELS,
    PRECISION_TARGET,
    PROMPT_VERSION,
    PROMPT_VERSION_ABSTAIN,
    SCHEMAS,
    THRESHOLD_GRID,
    WILSON_Z,
    K,
    build_prompt,
    check_judgements,
    choose_threshold,
    is_auto_accepted,
    label_map,
    order_by_verdict,
    prompt_template_sha,
    top_judgement,
    wilson_interval,
    with_cre_ids,
)
from scripts.cache_candidates import CANDIDATE_DIR, STANDARDS, slug_of
from scripts.rerank_candidates import check_deadline, lookup_search, split_info, topic_texts_for
from scripts.run_eval import K_MAX, log_dev_trial

CACHE_DIR = config.PROCESSED_DIR / "llm_cache"
DEFAULT_PAUSE_SECONDS = 6.0  # between calls at least: at most 10 per minute
# Scored runs use ONE provider, no fallback (owner). Gemini until the sixth amendment;
# both Gemini free-tier models failed, so since 2026-12-02 it is Groq (openai/gpt-oss-120b).
SCORED_PROVIDER = "groq"
# Groq free-tier limits for openai/gpt-oss-120b, from Groq's rate-limits page (checked
# 2026-12-02): 30 requests/min, 1K requests/day, 8K tokens/min, 200K tokens/day. Calls are
# spaced by the tokens each answer used (token_pause), so that on average at most
# TPM_SHARE of the per-minute token limit is spent. No entry (Gemini): fixed pause only.
TOKENS_PER_MINUTE = {"openai/gpt-oss-120b": 8000}
TPM_SHARE = 0.9
UNKNOWN_TOKENS_PAUSE = 60.0  # an answer without token usage: wait a full minute
PER_MINUTE_FALLBACK_WAIT = 60.0  # a per-minute 429 without a retry-after header
# Operational retry (owner, 2026-11-30): only a temporary server error is retried, for the
# same case, with growing waits; it never changes a prompt, a score or the answered count.
RETRY_CODES = (503, 504)
RETRY_WAITS = (30.0, 60.0, 120.0)  # seconds before retry 1, 2, 3
RETRY_JITTER = 0.10  # each wait is randomly 10% shorter or longer
EXTRA_REQUESTS = 10  # hard cap on requests in one run = max-calls + this


@dataclass(frozen=True)
class Step:
    """One pre-declared verifier step (docs/ABLATION.md): its prompt and its file names."""

    label: str  # as in the ablation table, e.g. "step 4"
    prompt_version: str  # verifier.PROMPT_VERSION ("v3") or PROMPT_VERSION_ABSTAIN ("v4")
    run_prefix: str  # result files: <run_prefix>-<model>_<standard>.json
    method: str  # the run_config "method"


STEP4 = Step("step 4", PROMPT_VERSION, "w2_dev_s4_verify", "hybrid+llm-verifier")
STEP5 = Step("step 5", PROMPT_VERSION_ABSTAIN, "w2_dev_s5_abstain", "hybrid+llm-verifier+abstain")
VERIFIER_STEPS = {4: STEP4, 5: STEP5}


def model_slug(model: str) -> str:
    """A model id usable in a file name (e.g. 'openai/gpt-oss-120b' -> 'openai-gpt-oss-120b')."""
    return model.replace("/", "-")


def run_name(model: str, standard: str, step: Step = STEP4) -> str:
    """Result file name of a verifier step's run for one standard."""
    return f"{step.run_prefix}-{model_slug(model)}_{slug_of(standard)}"


def threshold_file(model: str, step: Step = STEP4) -> Path:
    """Where the combined-DEV confidence-threshold table is written."""
    return config.RESULTS_DIR / f"{step.run_prefix}-{model_slug(model)}_threshold.json"


def output_files(model: str, step: Step = STEP4) -> list[Path]:
    """Every file one scoring writes (besides dev-trials.log): 3 results + the threshold."""
    results = [config.RESULTS_DIR / f"{run_name(model, s, step)}.json" for s in STANDARDS]
    return [*results, threshold_file(model, step)]


def refuse_if_scored(model: str, step: Step = STEP4) -> None:
    """Stop if any output of this step already exists, so a scoring is never written twice.

    Scoring again would overwrite the result files and append a second set of
    dev-trials.log lines for the same run. Re-scoring is a deliberate act: the owner
    deletes the files first.
    """
    existing = [path.name for path in output_files(model, step) if path.exists()]
    if existing:
        raise SystemExit(
            f"STOP: {step.label} was already scored ({', '.join(existing)} in "
            f"{config.RESULTS_DIR}). Nothing was called or written. To re-score, delete "
            "these files deliberately first (dev-trials.log keeps the earlier lines)."
        )


def refuse_blocked_env(environ: Mapping[str, str]) -> None:
    """Stop before any call while a shell variable could redirect or copy the prompts.

    Those variables (llm_client.BLOCKED_ENV_VARS) can switch the Gemini backend or
    endpoint, or send every prompt to LangSmith. Only their names are printed, never
    their values. The owner unsets them for this one command.
    """
    blocked = blocked_env_vars_set(environ)
    if blocked:
        unset = " ".join(f"-u {name}" for name in blocked)
        raise SystemExit(
            f"STOP before any call: set in the shell: {', '.join(blocked)}. They could send "
            "the prompts to another Gemini backend or endpoint, or a copy to LangSmith. "
            f"Unset them for this command: env {unset} uv run python -m "
            "scripts.verify_candidates --max-calls N"
        )


def make_item(
    standard: str,
    row: dict[str, Any],
    texts: dict[str, str],
    provider: str,
    model: str,
    step: Step = STEP4,
) -> dict[str, Any]:
    """One DEV case's work item: prompt, label map, candidate lists and cache file (no call).

    The prompt is built from the topic texts only; the ids stay in "labels" (letter ->
    cre_id), which is never sent. The cache key covers the model, the prompt wording and
    schema, the rendered prompt, the shown ids in order and the settings (llm_cache).
    """
    all_ids = [c for c, _ in row["candidates"]]
    shown_ids = all_ids[:K]
    shown_texts = [texts[c] for c in shown_ids]
    prompt = build_prompt(row["query_text"], shown_texts, step.prompt_version)
    template_sha = prompt_template_sha(step.prompt_version)
    key = cache_key(provider, model, template_sha, prompt, shown_ids, settings_for(model))
    return {
        "standard": standard,
        "row": row,
        "all_ids": all_ids,
        "shown_ids": shown_ids,
        "labels": label_map(shown_ids),
        "prompt": prompt,
        "id_stripping": id_stripping(row["query_text"], shown_texts),
        "path": cache_path(CACHE_DIR / provider / model_slug(model), key),
    }


def id_stripping(query: str, texts: list[str]) -> dict[str, Any]:
    """What build_prompt strips from this case's query and shown texts (for the dry run).

    "removed": (where, kind, id) for every id taken out ("query" or the candidate letter);
    "texts_checked" / "texts_ok": how many texts kept all their other words, in order.
    """
    removed: list[tuple[str, str, str]] = []
    ok = 0
    for where, text in [("query", query), *zip(LABELS, texts, strict=False)]:
        stripped, gone = strip_ids(text)
        removed += [(where, kind, ident) for kind, ident in gone]
        ok += only_ids_removed(text, stripped, gone)
    return {"removed": removed, "texts_checked": 1 + len(texts), "texts_ok": ok}


def build_items(
    standard: str, provider: str, model: str, step: Step = STEP4
) -> list[dict[str, Any]]:
    """One item per DEV case of one standard (no calls)."""
    texts = topic_texts_for(standard)
    rows = read_jsonl(CANDIDATE_DIR / f"{slug_of(standard)}.jsonl")
    return [make_item(standard, row, texts, provider, model, step) for row in rows]


def print_plan(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Print cases, cached answers and calls still needed, per standard; return the uncached."""
    todo = [it for it in items if not it["path"].exists()]
    for standard in STANDARDS:
        mine = [it for it in items if it["standard"] == standard]
        n_todo = sum(1 for it in mine if not it["path"].exists())
        print(f"{standard}: {len(mine)} DEV cases, {len(mine) - n_todo} cached, {n_todo} to call")
    chars = [len(it["prompt"]) for it in items]
    print(
        f"prompt size: mean {statistics.mean(chars):.0f} chars, max {max(chars)} chars "
        f"(rough token estimate chars/4: mean {statistics.mean(chars) / 4:.0f}, "
        f"max {max(chars) / 4:.0f}; not the provider's count)"
    )
    print_id_stripping(items)
    ceiling = [recall_at_k(it["shown_ids"], it["row"]["gold_cre_ids"], K) for it in items]
    print(
        f"ceiling: re-ordering only the top {K} can reach at most recall@5 = step 1b's "
        f"recall@{K} on combined DEV = {statistics.mean(ceiling):.4f} (n={len(ceiling)})"
    )
    return todo


def print_id_stripping(items: list[dict[str, Any]]) -> None:
    """Per standard: ids stripped from the prompts (by kind) and the "nothing else cut" check."""
    for standard in STANDARDS:
        mine = [it["id_stripping"] for it in items if it["standard"] == standard]
        kinds = Counter(kind for s in mine for _where, kind, _ident in s["removed"])
        in_query = sum(1 for s in mine for where, _k, _i in s["removed"] if where == "query")
        total = sum(kinds.values())
        print(
            f"ids stripped, {standard}: {total} over {len(mine)} prompts ({in_query} from "
            f"queries); by kind: {dict(sorted(kinds.items()))}"
        )
    checked = sum(it["id_stripping"]["texts_checked"] for it in items)
    ok = sum(it["id_stripping"]["texts_ok"] for it in items)
    print(f"nothing else cut: {ok} of {checked} query/candidate texts kept every other word")
    if ok != checked:
        raise SystemExit("STOP: id stripping removed something that is not an id")


def status_code(error: BaseException) -> int | None:
    """The HTTP status code of an API error, or None if it has none.

    Groq errors carry an int `.status_code` (their `.code` is a text such as
    "rate_limit_exceeded"). Gemini server errors (5xx) carry an int `.code`; LangChain
    re-raises Gemini client errors (4xx) with the original error (which has `.code`) as
    `__cause__`. Both are looked for along the `__cause__` chain; then the message
    ("... 429 RESOURCE_EXHAUSTED ..." or Groq's "Error code: 429 - ..."). Only values
    100-599 count. No code (e.g. a network error) -> None: never retried.
    """
    seen: BaseException | None = error
    while seen is not None:
        for name in ("status_code", "code"):
            code = getattr(seen, name, None)
            if isinstance(code, int) and 100 <= code <= 599:
                return code
        seen = seen.__cause__
    text = str(error)
    found = re.search(r"\b([1-5]\d\d) [A-Z_]{4,}", text) or re.search(
        r"Error code: ([1-5]\d\d)\b", text
    )
    return int(found.group(1)) if found else None


def rate_limit_window(error: BaseException) -> str | None:
    """For a 429: "day" or "minute", from the limit its message names; None if unclear.

    Groq names the limit that was hit, e.g. "... on tokens per minute (TPM): Limit 8000,
    Used 7000, Requested 2000 ...". A per-day limit is checked first, so a message naming
    both counts as "day" (the run stops).
    """
    text = str(error)
    if re.search(r"\((?:RPD|TPD)\)|per day", text):
        return "day"
    if re.search(r"\((?:RPM|TPM|ITPM|OTPM)\)|per minute", text):
        return "minute"
    return None


def retry_after_seconds(error: BaseException) -> float | None:
    """The `retry-after` header of a 429, in seconds, or None if there is none.

    Groq sets it on every 429 (its rate-limits page). The groq SDK error keeps the HTTP
    response as `.response`; it is looked for along the `__cause__` chain.
    """
    seen: BaseException | None = error
    while seen is not None:
        headers = getattr(getattr(seen, "response", None), "headers", None)
        value = headers.get("retry-after") if headers is not None else None
        if value is not None:
            try:
                return float(value)
            except ValueError:
                return None
        seen = seen.__cause__
    return None


def token_pause(tokens: int | None, tokens_per_minute: int | None) -> float:
    """Seconds to wait after an answer that used `tokens`, to stay under the minute limit.

    Spending at most TPM_SHARE of the per-minute limit means waiting
    60 s x tokens / (TPM_SHARE x limit), e.g. 3,600 tokens at 8K per minute -> 30 s.
    No known limit (Gemini) -> 0 (the fixed --pause-seconds still applies). No token
    count in the answer -> UNKNOWN_TOKENS_PAUSE (a full minute).
    """
    if tokens_per_minute is None:
        return 0.0
    if not tokens:
        return UNKNOWN_TOKENS_PAUSE
    return 60.0 * tokens / (TPM_SHARE * tokens_per_minute)


def retry_wait(retry: int, rng: random.Random) -> float:
    """Seconds to wait before retry number `retry` (0, 1, 2): about 30, 60, 120, +-10%."""
    return RETRY_WAITS[retry] * rng.uniform(1 - RETRY_JITTER, 1 + RETRY_JITTER)


def failure_summary(failures: list[dict[str, Any]]) -> str:
    """One line per failed request: time, HTTP code, case, and what was done."""
    if not failures:
        return "failed requests: none"
    lines = [f"failed requests: {len(failures)}"]
    lines += [
        f"  {f['time']}  {f['code'] if f['code'] is not None else 'no code'}  "
        f"{f['case_id']}  -> {f['action']}"
        for f in failures
    ]
    return "\n".join(lines)


def make_calls(
    todo: list[dict[str, Any]],
    provider: str,
    model: str,
    args: argparse.Namespace,
    step: Step = STEP4,
) -> int:
    """Get answers for uncached items, at most args.max_calls ANSWERS; cache each at once.

    Refuses first, before reading the key or building the client, while a shell variable
    could redirect or copy the prompts (refuse_blocked_env). A request that fails with a
    temporary server error (503/504) is retried for the same case, up to 3 times, after
    about 30, 60 and 120 s (operational only: same prompt, same scoring). A 429 for a
    per-minute limit is retried the same way, after its retry-after time. Any other error
    (a 429 for a per-day or unclear limit, any other 4xx, no status code) stops the run at
    once; for a 429 the stop message gives the retry-after time. The run also stops if the
    total number of requests reaches max_calls + EXTRA_REQUESTS. Calls are spaced by at
    least --pause-seconds, and by token_pause for a model with a known per-minute token
    limit. Every answer received so far stays cached; every failed request is listed.
    """
    from compliance_mapper.env_file import read_key
    from compliance_mapper.llm_client import KEY_NAMES, make_llm_call

    refuse_blocked_env(os.environ)
    api_key = read_key(KEY_NAMES[provider])
    call = make_llm_call(provider, model, api_key, SCHEMAS[step.prompt_version])
    rng = random.Random()
    request_cap = args.max_calls + EXTRA_REQUESTS
    made = 0
    requests = 0
    failures: list[dict[str, Any]] = []
    tokens_per_minute = TOKENS_PER_MINUTE.get(model)
    last_tokens: int | None = None

    def stop(reason: str) -> SystemExit:
        """The exception that ends the run, with the answered/failed counts and the list."""
        return SystemExit(
            f"STOP after {made} answered calls + {len(failures)} failed request(s) "
            f"({requests} requests in total; a failed request may still count against the "
            f"quota): {reason}\n{failure_summary(failures)}"
        )

    for item in todo[: args.max_calls]:
        check_deadline(args.stop_at)
        if made:
            time.sleep(max(args.pause_seconds, token_pause(last_tokens, tokens_per_minute)))
        case_id = item["row"]["case_id"]
        for retry in range(len(RETRY_WAITS) + 1):
            if requests >= request_cap:
                raise stop(f"hard cap of {request_cap} requests (max-calls + {EXTRA_REQUESTS})")
            requests += 1
            try:
                response = call(item["prompt"])
                break
            except Exception as error:
                code = status_code(error)
                message = str(error).replace(api_key, "[key]")
                window = rate_limit_window(error) if code == 429 else None
                after = retry_after_seconds(error) if code == 429 else None
                per_minute = window == "minute"
                retryable = code in RETRY_CODES or per_minute
                will_retry = retryable and retry < len(RETRY_WAITS)
                failures.append(
                    {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "code": code,
                        "case_id": case_id,
                        "action": f"retry {retry + 1} of {len(RETRY_WAITS)}"
                        if will_retry
                        else "stop",
                    }
                )
                if not will_retry:
                    reason = f"{type(error).__name__}: {message}"
                    if code == 429:
                        reason += f"\n429 limit: {window or 'unclear'}; retry-after: {after} s"
                    raise stop(reason) from None
                if per_minute:
                    wait = (after if after is not None else PER_MINUTE_FALLBACK_WAIT) + 1.0
                else:
                    wait = retry_wait(retry, rng)
                print(f"{code} on {case_id}: waiting {wait:.0f} s, then retry {retry + 1}")
                time.sleep(wait)
        made += 1
        last_tokens = (response.get("usage") or {}).get("total_tokens")
        record = {
            **response,
            "provider": provider,
            "model": model,
            "prompt_version": step.prompt_version,
            "prompt_template_sha256": prompt_template_sha(step.prompt_version),
            "prompt_sha256": sha256_text(item["prompt"]),  # which exact prompt was answered
            "settings": settings_for(model),
            "labels": item["labels"],  # letter -> cre_id; for audit, never sent to the LLM
            "case_id": case_id,
            "answered_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        write_cached(item["path"], record)
        print(f"{made}/{min(len(todo), args.max_calls)} {case_id}")
    print(f"answered calls: {made}; requests: {requests}")
    print(failure_summary(failures))
    return made


def position_scores(order: list[str]) -> list[tuple[str, float]]:
    """Pair each id with 1 / (position + 1): 1.0, 0.5, 0.333..., strictly decreasing.

    Why: the runner re-sorts every search result by score, then cre_id, before scoring it
    (metrics.rank_results). A score that strictly decreases along the final order makes
    that sort keep the order exactly, so the result file ranks topics as judge_case does.
    The LLM confidence cannot be the score: a "related" topic with a higher confidence
    than a "match" would jump above it, and ties would be broken by cre_id instead of the
    retriever's rank. The confidences stay in the cache records.
    """
    return [(cre_id, 1.0 / (position + 1)) for position, cre_id in enumerate(order)]


def judge_case(item: dict[str, Any]) -> dict[str, Any]:
    """Final order (with position scores), #1 judgement, none_fit and failure for one case.

    The answer names candidates by letter; item["labels"] turns letters back into ids.
    A malformed answer keeps the retriever order and has no #1 judgement (never accepted).
    none_fit is the step-5 answer field, None for a step-4 answer or a malformed one. It
    does not change the order (step 5 ranks exactly like step 4).
    """
    record = read_cached(item["path"])
    if record is None:
        raise SystemExit(f"{item['row']['case_id']} has no cached answer")
    failure = record["parsing_error"] or check_judgements(record["parsed"], list(item["labels"]))
    if failure:  # keeps the retriever order and is never auto-accepted
        return {
            "ranked": position_scores(item["all_ids"]),
            "top": None,
            "none_fit": None,
            "failure": failure,
        }
    judgements = with_cre_ids(record["parsed"]["judgements"], item["labels"])
    order = order_by_verdict(item["all_ids"], judgements)
    return {
        "ranked": position_scores(order),
        "top": top_judgement(order, judgements),
        "none_fit": record["parsed"].get("none_fit"),
        "failure": None,
    }


def threshold_rows(judged: list[tuple[dict[str, Any], bool]]) -> list[dict[str, Any]]:
    """Coverage and precision of auto-accept at every grid threshold (combined DEV).

    judged: (case judgement, is the #1 a gold topic) per case, for ALL DEV cases. Accepted:
    the #1's verdict is "match" AND its confidence >= threshold, and for step 5 also
    none_fit is not true (verifier.is_auto_accepted; malformed answers never).
    Precision = correct accepted / accepted, with its 95% Wilson score interval
    (verifier.wilson_interval). Coverage = accepted / all DEV cases.
    """
    rows = []
    for threshold in THRESHOLD_GRID:
        accepted = [
            ok for j, ok in judged if is_auto_accepted(j["top"], j.get("none_fit"), threshold)
        ]
        n_correct = sum(accepted)
        ci = wilson_interval(n_correct, len(accepted)) if accepted else None
        rows.append(
            {
                "threshold": threshold,
                "accepted": len(accepted),
                "sent_to_review": len(judged) - len(accepted),
                "coverage": round(len(accepted) / len(judged), 6),
                "precision": round(n_correct / len(accepted), 6) if accepted else None,
                "precision_ci": [round(x, 6) for x in ci] if ci else None,
            }
        )
    return rows


def run_config_for(
    mine: list[dict[str, Any]],
    standard: str,
    provider: str,
    model: str,
    n_failed: int,
    step: Step = STEP4,
) -> dict[str, Any]:
    """The run_config written into one standard's step-4 or step-5 result file."""
    prompts_sha = hashlib.sha256("\n\n".join(it["prompt"] for it in mine).encode()).hexdigest()
    return {
        "search": "db",
        "model": config.embed_model_name(),
        "query_text": "title+statement" if standard == "NIST 800-53 v5" else "section",
        "split": split_info(standard),
        "method": step.method,
        "retriever": "step 1b (RRF k=60, depth 50, full-text on title only)",
        "llm_provider": provider,
        "llm_model": model,
        "llm_temperature": sent_temperature(model),  # None: none sent (fixed sampling)
        "llm_fallback": "off",
        "prompt_version": step.prompt_version,
        "prompt_template_sha256": prompt_template_sha(step.prompt_version),
        "prompts_sha256": prompts_sha,
        "verifier_k": K,
        "verifier_failures": n_failed,
        "score_meaning": "1/(position+1) in the final order, a rank code, not a probability; "
        "the final order is verdict, then (inside match only) confidence, then retriever rank"
        " for the judged top 10 (the rest after them in retriever order), or the retriever "
        "order for a verifier "
        "failure. The LLM confidences are in the cache records (data/processed/llm_cache/)",
    }


def score_standard(
    items: list[dict[str, Any]], standard: str, provider: str, model: str, step: Step = STEP4
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], bool]], list[dict[str, Any]]]:
    """Judge and score one standard's DEV cases; write nothing.

    Returns the result (same shape as every other run), each case's (judgement, is the
    #1 gold) for the threshold table, and the verifier failures.
    """
    mine = [it for it in items if it["standard"] == standard]
    by_query = {}
    judged_all = []
    failures = []
    for item in mine:
        judged = judge_case(item)
        judged["gold_in_top10"] = bool(set(item["row"]["gold_cre_ids"]) & set(item["shown_ids"]))
        by_query[item["row"]["query_text"]] = judged["ranked"]
        judged_all.append((judged, judged["ranked"][0][0] in item["row"]["gold_cre_ids"]))
        if judged["failure"]:
            failures.append({"case_id": item["row"]["case_id"], "reason": judged["failure"]})
    if len(by_query) != len(mine):
        raise SystemExit(f"{standard}: two DEV cases share a query text; cannot map results")
    cases = [
        EvalCase(
            it["row"]["case_id"],
            standard,
            it["row"]["case_id"].split(":", 1)[1],
            it["row"]["query_text"],
            it["row"]["gold_cre_ids"],
        )
        for it in mine
    ]
    run_config = run_config_for(mine, standard, provider, model, len(failures), step)
    name = run_name(model, standard, step)
    result = run_eval(cases, lookup_search(by_query), standard, K_MAX, name, run_config)
    return result, judged_all, failures


def score_and_write(
    items: list[dict[str, Any]], provider: str, model: str, step: Step = STEP4
) -> None:
    """Score all three standards and the threshold table first; only then write them all.

    If any case cannot be scored, nothing is written. If any step-4 output already
    exists, it stops before scoring (refuse_if_scored), so dev-trials.log never gets a
    second set of lines for the same run.
    """
    refuse_if_scored(model, step)
    results = []
    judged_all: list[tuple[dict[str, Any], bool]] = []
    failures: list[dict[str, Any]] = []
    for standard in STANDARDS:
        result, judged, failed = score_standard(items, standard, provider, model, step)
        results.append(result)
        judged_all += judged
        failures += failed
    report = threshold_report(judged_all, failures, provider, model, token_totals(items), step)

    for result in results:
        write_result(result, config.RESULTS_DIR / f"{result['run_name']}.json")
        log_dev_trial(config.RESULTS_DIR, result)
        print(f"{result['run_name']}: recall@5 {result['metrics']['recall@5']:.4f}")
    out = threshold_file(model, step)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("grid", "chosen_threshold")}, indent=2))
    print(f"malformed answers: {report['malformed_answers']} of {report['n_cases']}")
    if report["chosen_threshold"] is None:
        print(f"NO threshold reaches a precision CI lower bound of {PRECISION_TARGET}.")


def none_fit_table(judged_all: list[tuple[dict[str, Any], bool]]) -> dict[str, Any]:
    """Step 5: how often none_fit is true, split by whether a gold topic was shown.

    "Shown" = a gold topic was among the 10 candidates. A good abstain signal is rarely
    true when the gold was shown and often true when it was not. Shares come with their
    95% Wilson CI. Malformed answers (no none_fit) are left out and counted.
    """
    out: dict[str, Any] = {}
    usable = [j for j, _ok in judged_all if j["failure"] is None]
    for name, shown in (("gold_in_top10", True), ("gold_not_in_top10", False)):
        group = [j for j in usable if j["gold_in_top10"] == shown]
        hits = sum(j["none_fit"] is True for j in group)
        ci = wilson_interval(hits, len(group)) if group else None
        out[name] = {
            "cases": len(group),
            "none_fit_true": hits,
            "share": round(hits / len(group), 6) if group else None,
            "share_ci": [round(x, 6) for x in ci] if ci else None,
        }
    out["none_fit_true_but_top1_match"] = sum(
        j["none_fit"] is True and j["top"]["verdict"] == "match" for j in usable
    )
    out["malformed_left_out"] = len(judged_all) - len(usable)
    return out


def threshold_report(
    judged_all: list[tuple[dict[str, Any], bool]],
    failures: list[dict[str, Any]],
    provider: str,
    model: str,
    tokens: dict[str, int],
    step: Step = STEP4,
) -> dict[str, Any]:
    """The combined-DEV confidence-threshold report: grid, chosen threshold, failures.

    The rule text states the owner's auto-accept definition, so the JSON explains itself.
    Step 5 adds the none_fit condition to the rule and the none_fit table.
    """
    rows = threshold_rows(judged_all)
    abstain = step.prompt_version == PROMPT_VERSION_ABSTAIN
    report = {
        "step": step.label,
        "set": "combined DEV",
        "n_cases": len(judged_all),
        "llm_provider": provider,
        "llm_model": model,
        "prompt_version": step.prompt_version,
        "prompt_template_sha256": prompt_template_sha(step.prompt_version),
        "rule": ("auto-accept = none_fit is false AND " if abstain else "auto-accept = ")
        + "the #1 after verification has verdict match AND confidence "
        ">= threshold; it is correct if it is one of the case's gold topics; a "
        "malformed answer is never accepted. Precision = correct accepted / accepted (95% "
        f"CI: Wilson score interval for a proportion, z = {WILSON_Z}; unlike a bootstrap it "
        "does not collapse to [1, 1] when a few accepted cases are all correct); coverage "
        f"= accepted / all {len(judged_all)} DEV cases. Chosen threshold = the lowest in "
        f"the grid whose precision 95% CI lower bound >= {PRECISION_TARGET}; coverage "
        "always reported; target never lowered",
        "precision_target": PRECISION_TARGET,
        "precision_ci_method": "wilson",
        "grid": rows,
        "chosen_threshold": choose_threshold(rows, PRECISION_TARGET),
        "verifier_failures": failures,
        "malformed_answers": len(failures),
        "tokens": tokens,
    }
    if abstain:
        report["none_fit"] = none_fit_table(judged_all)
    return report


def token_totals(items: list[dict[str, Any]]) -> dict[str, int]:
    """Summed token usage over every cached answer, as reported by the provider.

    "thinking_tokens" is the part of the output the model spent on its own reasoning
    (usage "output_token_details" -> "reasoning"; Gemini's thinking is on). It is already
    included in "output_tokens".
    """
    totals = {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0}
    for item in items:
        usage = (read_cached(item["path"]) or {}).get("usage") or {}
        totals["input_tokens"] += int(usage.get("input_tokens", 0))
        totals["output_tokens"] += int(usage.get("output_tokens", 0))
        details = usage.get("output_token_details") or {}
        totals["thinking_tokens"] += int(details.get("reasoning", 0))
    return totals


def non_negative_int(text: str) -> int:
    """argparse type for --max-calls: a whole number >= 0 (0 = score a full cache only)."""
    value = int(text)  # not a whole number: argparse reports the ValueError itself
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more, got {value}")
    return value


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """The command-line options (argv=None reads sys.argv)."""
    parser = argparse.ArgumentParser(description="LLM verifier on DEV (week 2 step 4)")
    parser.add_argument("--dry-run", action="store_true", help="count calls; make none")
    parser.add_argument(
        "--max-calls",
        type=non_negative_int,
        default=None,
        help="at most N API calls (0: make none, score if every case is cached)",
    )
    parser.add_argument("--pause-seconds", type=float, default=DEFAULT_PAUSE_SECONDS)
    parser.add_argument("--stop-at", default=None, help="local time HH:MM; stop cleanly")
    parser.add_argument(
        "--step",
        type=int,
        choices=sorted(VERIFIER_STEPS),
        default=4,
        help="4: prompt v3 (default); 5: prompt v4, abstain (none_fit)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Plan the calls; with --dry-run stop there; else call, cache, and score when complete."""
    args = parse_args(argv)
    if not args.dry_run and args.max_calls is None:
        raise SystemExit("a real run needs --max-calls N (see --dry-run for the count)")
    provider, model = SCORED_PROVIDER, MODELS[SCORED_PROVIDER]
    step = VERIFIER_STEPS[args.step]

    items = [it for s in STANDARDS for it in build_items(s, provider, model, step)]
    print(
        f"{step.label}: provider {provider}, model {model}, prompt {step.prompt_version} "
        f"(wording+schema sha256 {prompt_template_sha(step.prompt_version)[:12]}), "
        f"settings {settings_for(model)}"
    )
    todo = print_plan(items)
    if args.dry_run:
        print(
            f"API calls a full run would make: {len(todo)} (one per uncached case; client "
            "retries off; a 503/504 or a per-minute 429 is retried for the same case up to 3"
            " times, any other error stops the run; failed requests are listed). Dry run: no"
            " call made."
        )
        return 0
    refuse_if_scored(model, step)  # before any call: answers for a scored run can't be scored
    made = make_calls(todo, provider, model, args, step) if todo and args.max_calls > 0 else 0
    print(f"API calls made this run: {made}")
    left = sum(1 for it in items if not it["path"].exists())
    if left:
        print(f"{left} DEV cases still have no answer; results NOT written (re-run resumes)")
        return 0
    score_and_write(items, provider, model, step)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
