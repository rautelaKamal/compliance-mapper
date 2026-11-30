"""Step 4: the LLM verifier judges step 1b's top 10 for every DEV case.

Run:
  uv run python -m scripts.verify_candidates --dry-run       # NO calls: exact call count
  uv run python -m scripts.verify_candidates --max-calls N   # at most N API calls

How it works:
1. For each DEV case, take the cached step-1b candidates (data/processed/candidates/
   step1b/, the same lists step 3 used) and build one prompt from the query and the top
   K=10 candidates' index texts (case's standard held out), labelled "A".."J". The LLM
   never sees a topic id; the label -> id map stays in the code (and in the cache record,
   for audit).
2. Each prompt's answer is cached on disk (data/processed/llm_cache/), keyed by model,
   prompt wording/schema hash, rendered prompt, shown ids and settings. Only uncached
   cases are sent. Client retries are off and the run stops at the first API error, so a
   run makes at most one call per uncached case: the dry run's count is exact.
3. Only when EVERY case has an answer are results written: one result file per standard
   (re-ordered lists, scored like every other run), dev-trials.log lines, and the
   confidence-threshold table for combined DEV (EVAL-RULES section 6).
One provider, one model per run; no fallback (owner, 2026-11-30).
"""

import argparse
import hashlib
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from compliance_mapper import config
from compliance_mapper.bootstrap import bootstrap_ci
from compliance_mapper.eval_cases import EvalCase
from compliance_mapper.llm_cache import cache_key, cache_path, read_cached, write_cached
from compliance_mapper.llm_client import SETTINGS, TEMPERATURE
from compliance_mapper.metrics import recall_at_k
from compliance_mapper.records import read_jsonl
from compliance_mapper.runner import run_eval, write_result
from compliance_mapper.verifier import (
    PRECISION_TARGET,
    PROMPT_VERSION,
    THRESHOLD_GRID,
    K,
    build_prompt,
    check_judgements,
    choose_threshold,
    is_accepted,
    label_map,
    order_by_verdict,
    prompt_template_sha,
    top_judgement,
    with_cre_ids,
)
from scripts.cache_candidates import CANDIDATE_DIR, STANDARDS, slug_of
from scripts.rerank_candidates import check_deadline, lookup_search, split_info, topic_texts_for
from scripts.run_eval import K_MAX, log_dev_trial

CACHE_DIR = config.PROCESSED_DIR / "llm_cache"
DEFAULT_PAUSE_SECONDS = 6.0  # between calls: at most 10 per minute


def model_slug(model: str) -> str:
    """A model id usable in a file name (e.g. 'openai/gpt-oss-120b' -> 'openai-gpt-oss-120b')."""
    return model.replace("/", "-")


def run_name(model: str, standard: str) -> str:
    """Result file name of the step-4 run for one standard."""
    return f"w2_dev_s4_verify-{model_slug(model)}_{slug_of(standard)}"


def threshold_file(model: str) -> Path:
    """Where the combined-DEV confidence-threshold table is written."""
    return config.RESULTS_DIR / f"w2_dev_s4_verify-{model_slug(model)}_threshold.json"


def make_item(
    standard: str, row: dict[str, Any], texts: dict[str, str], provider: str, model: str
) -> dict[str, Any]:
    """One DEV case's work item: prompt, label map, candidate lists and cache file (no call).

    The prompt is built from the topic texts only; the ids stay in "labels" (letter ->
    cre_id), which is never sent. The cache key covers the model, the prompt wording and
    schema, the rendered prompt, the shown ids in order and the settings (llm_cache).
    """
    all_ids = [c for c, _ in row["candidates"]]
    shown_ids = all_ids[:K]
    prompt = build_prompt(row["query_text"], [texts[c] for c in shown_ids])
    key = cache_key(provider, model, prompt_template_sha(), prompt, shown_ids, SETTINGS)
    return {
        "standard": standard,
        "row": row,
        "all_ids": all_ids,
        "shown_ids": shown_ids,
        "labels": label_map(shown_ids),
        "prompt": prompt,
        "path": cache_path(CACHE_DIR / provider / model_slug(model), key),
    }


def build_items(standard: str, provider: str, model: str) -> list[dict[str, Any]]:
    """One item per DEV case of one standard (no calls)."""
    texts = topic_texts_for(standard)
    rows = read_jsonl(CANDIDATE_DIR / f"{slug_of(standard)}.jsonl")
    return [make_item(standard, row, texts, provider, model) for row in rows]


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
    ceiling = [recall_at_k(it["shown_ids"], it["row"]["gold_cre_ids"], K) for it in items]
    print(
        f"ceiling: re-ordering only the top {K} can reach at most recall@5 = step 1b's "
        f"recall@{K} on combined DEV = {statistics.mean(ceiling):.4f} (n={len(ceiling)})"
    )
    return todo


def make_calls(
    todo: list[dict[str, Any]], provider: str, model: str, args: argparse.Namespace
) -> int:
    """Call the API for uncached items, at most args.max_calls; cache each answer at once.

    Stops at the first API error (exit status 3), keeping every answer cached so far.
    """
    from compliance_mapper.env_file import read_key
    from compliance_mapper.llm_client import KEY_NAMES, make_llm_call

    api_key = read_key(KEY_NAMES[provider])
    call = make_llm_call(provider, model, api_key)
    made = 0
    for item in todo[: args.max_calls]:
        check_deadline(args.stop_at)
        if made:
            time.sleep(args.pause_seconds)
        try:
            response = call(item["prompt"])
        except Exception as error:  # rate limit, network, server: stop, keep the cache
            message = str(error).replace(api_key, "[key]")
            raise SystemExit(
                f"STOP after {made} calls: {type(error).__name__}: {message}"
            ) from None
        made += 1
        record = {
            **response,
            "provider": provider,
            "model": model,
            "prompt_version": PROMPT_VERSION,
            "prompt_template_sha256": prompt_template_sha(),
            "settings": SETTINGS,
            "labels": item["labels"],  # letter -> cre_id; for audit, never sent to the LLM
            "case_id": item["row"]["case_id"],
            "answered_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        write_cached(item["path"], record)
        print(f"{made}/{min(len(todo), args.max_calls)} {item['row']['case_id']}")
    return made


def judge_case(item: dict[str, Any]) -> dict[str, Any]:
    """Final order, #1 judgement and failure reason for one case, from its cached answer.

    The answer names candidates by letter; item["labels"] turns letters back into ids.
    A malformed answer keeps the retriever order and has no #1 judgement (never accepted).
    """
    record = read_cached(item["path"])
    if record is None:
        raise SystemExit(f"{item['row']['case_id']} has no cached answer")
    failure = record["parsing_error"] or check_judgements(record["parsed"], list(item["labels"]))
    retriever = {c: float(s) for c, s in item["row"]["candidates"]}
    if failure:  # keeps the retriever order and is never auto-accepted
        return {
            "ranked": [(c, retriever[c]) for c in item["all_ids"]],
            "top": None,
            "failure": failure,
        }
    judgements = with_cre_ids(record["parsed"]["judgements"], item["labels"])
    order = order_by_verdict(item["all_ids"], judgements)
    confidence = {j["cre_id"]: float(j["confidence"]) for j in judgements}
    return {
        "ranked": [(c, confidence.get(c, 0.0)) for c in order],
        "top": top_judgement(order, judgements),
        "failure": None,
    }


def threshold_rows(judged: list[tuple[dict[str, Any], bool]]) -> list[dict[str, Any]]:
    """Coverage and precision of auto-accept at every grid threshold (combined DEV).

    judged: (case judgement, is the #1 a gold topic) per case, for ALL DEV cases. Accepted:
    the #1's confidence >= threshold (malformed answers never). Precision = correct
    accepted / accepted, with a percentile-bootstrap CI over the accepted cases (same
    resamples and seed as every other CI). Coverage = accepted / all DEV cases.
    """
    rows = []
    for threshold in THRESHOLD_GRID:
        correct = [float(ok) for j, ok in judged if is_accepted(j["top"], threshold)]
        rows.append(
            {
                "threshold": threshold,
                "accepted": len(correct),
                "sent_to_review": len(judged) - len(correct),
                "coverage": round(len(correct) / len(judged), 6),
                "precision": round(sum(correct) / len(correct), 6) if correct else None,
                "precision_ci": [round(x, 6) for x in bootstrap_ci(correct)] if correct else None,
            }
        )
    return rows


def score_and_write(items: list[dict[str, Any]], provider: str, model: str) -> None:
    """Write the result files, dev-trials.log lines and the threshold table."""
    judged_all: list[tuple[dict[str, Any], bool]] = []
    failures = []
    for standard in STANDARDS:
        mine = [it for it in items if it["standard"] == standard]
        by_query = {}
        n_failed = 0
        for item in mine:
            judged = judge_case(item)
            by_query[item["row"]["query_text"]] = judged["ranked"]
            is_gold = judged["ranked"][0][0] in item["row"]["gold_cre_ids"]
            judged_all.append((judged, is_gold))
            if judged["failure"]:
                n_failed += 1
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
        prompts_sha = hashlib.sha256("\n\n".join(it["prompt"] for it in mine).encode()).hexdigest()
        run_config = {
            "search": "db",
            "model": config.embed_model_name(),
            "query_text": "title+statement" if standard == "NIST 800-53 v5" else "section",
            "split": split_info(standard),
            "method": "hybrid+llm-verifier",
            "retriever": "step 1b (RRF k=60, depth 50, full-text on title only)",
            "llm_provider": provider,
            "llm_model": model,
            "llm_temperature": TEMPERATURE,
            "llm_fallback": "off",
            "prompt_version": PROMPT_VERSION,
            "prompt_template_sha256": prompt_template_sha(),
            "prompts_sha256": prompts_sha,
            "verifier_k": K,
            "verifier_failures": n_failed,
            "score_meaning": "verifier confidence for the judged top 10, 0.0 for the rest; "
            "verifier failures keep the retriever's scores",
        }
        name = run_name(model, standard)
        result = run_eval(cases, lookup_search(by_query), standard, K_MAX, name, run_config)
        write_result(result, config.RESULTS_DIR / f"{name}.json")
        log_dev_trial(config.RESULTS_DIR, result)
        print(f"{name}: recall@5 {result['metrics']['recall@5']:.4f}")

    report = threshold_report(judged_all, failures, provider, model, token_totals(items))
    out = threshold_file(model)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("grid", "chosen_threshold")}, indent=2))
    print(f"malformed answers: {report['malformed_answers']} of {report['n_cases']}")
    if report["chosen_threshold"] is None:
        print(f"NO threshold reaches a precision CI lower bound of {PRECISION_TARGET}.")


def threshold_report(
    judged_all: list[tuple[dict[str, Any], bool]],
    failures: list[dict[str, Any]],
    provider: str,
    model: str,
    tokens: dict[str, int],
) -> dict[str, Any]:
    """The combined-DEV confidence-threshold report: grid, chosen threshold, failures.

    The rule text states the owner's auto-accept definition, so the JSON explains itself.
    """
    rows = threshold_rows(judged_all)
    return {
        "set": "combined DEV",
        "n_cases": len(judged_all),
        "llm_provider": provider,
        "llm_model": model,
        "prompt_version": PROMPT_VERSION,
        "prompt_template_sha256": prompt_template_sha(),
        "rule": "auto-accept = the #1 after verification has confidence >= threshold, "
        "whatever its verdict; it is correct if it is one of the case's gold topics; a "
        "malformed answer is never accepted. Precision = correct accepted / accepted (95% "
        "CI: percentile bootstrap over the accepted cases); coverage = accepted / all "
        f"{len(judged_all)} DEV cases. Chosen threshold = the lowest in the grid whose "
        f"precision 95% CI lower bound >= {PRECISION_TARGET}; coverage always reported; "
        "target never lowered",
        "precision_target": PRECISION_TARGET,
        "grid": rows,
        "chosen_threshold": choose_threshold(rows, PRECISION_TARGET),
        "verifier_failures": failures,
        "malformed_answers": len(failures),
        "tokens": tokens,
    }


def token_totals(items: list[dict[str, Any]]) -> dict[str, int]:
    """Summed token usage over every cached answer, as reported by the provider."""
    totals = {"input_tokens": 0, "output_tokens": 0}
    for item in items:
        usage = (read_cached(item["path"]) or {}).get("usage") or {}
        for name in totals:
            totals[name] += int(usage.get(name, 0))
    return totals


def main() -> int:
    """Plan the calls; with --dry-run stop there; else call, cache, and score when complete."""
    from compliance_mapper.llm_client import MODELS

    parser = argparse.ArgumentParser(description="LLM verifier on DEV (week 2 step 4)")
    parser.add_argument("--provider", choices=sorted(MODELS), default="gemini")
    parser.add_argument("--dry-run", action="store_true", help="count calls; make none")
    parser.add_argument("--max-calls", type=int, default=None, help="at most N API calls")
    parser.add_argument("--pause-seconds", type=float, default=DEFAULT_PAUSE_SECONDS)
    parser.add_argument("--stop-at", default=None, help="local time HH:MM; stop cleanly")
    args = parser.parse_args()
    provider, model = args.provider, MODELS[args.provider]

    items = [it for s in STANDARDS for it in build_items(s, provider, model)]
    print(
        f"provider {provider}, model {model}, prompt {PROMPT_VERSION} (wording+schema "
        f"sha256 {prompt_template_sha()[:12]}), settings {SETTINGS}"
    )
    todo = print_plan(items)
    if args.dry_run:
        print(
            f"API calls a full run would make: {len(todo)} (one per uncached case; client "
            "retries off; the run stops at the first error). Dry run: no call made."
        )
        return 0
    if args.max_calls is None:
        raise SystemExit("a real run needs --max-calls N (see --dry-run for the count)")
    made = make_calls(todo, provider, model, args) if todo else 0
    print(f"API calls made this run: {made}")
    left = sum(1 for it in items if not it["path"].exists())
    if left:
        print(f"{left} DEV cases still have no answer; results NOT written (re-run resumes)")
        return 0
    score_and_write(items, provider, model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
