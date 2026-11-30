"""Step 4: the LLM verifier judges step 1b's top 10 for every DEV case.

Run:
  uv run python -m scripts.verify_candidates --dry-run       # NO calls: exact call count
  uv run python -m scripts.verify_candidates --max-calls N   # at most N API calls (N >= 0;
                                                             # 0 = score a full cache)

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
Gemini only, one model per run; no fallback (owner, 2026-11-30).
"""

import argparse
import hashlib
import json
import os
import statistics
import time
from collections import Counter
from collections.abc import Mapping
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
from compliance_mapper.llm_client import MODELS, SETTINGS, TEMPERATURE, blocked_env_vars_set
from compliance_mapper.metrics import recall_at_k
from compliance_mapper.prompt_ids import only_ids_removed, strip_ids
from compliance_mapper.records import read_jsonl
from compliance_mapper.runner import run_eval, write_result
from compliance_mapper.verifier import (
    LABELS,
    PRECISION_TARGET,
    PROMPT_VERSION,
    THRESHOLD_GRID,
    WILSON_Z,
    K,
    build_prompt,
    check_judgements,
    choose_threshold,
    is_accepted,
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
DEFAULT_PAUSE_SECONDS = 6.0  # between calls: at most 10 per minute
# Scored runs use Gemini only, no fallback (owner, 2026-11-30). The Groq client stays in
# llm_client.py for the live API later; it never makes a scored number.
SCORED_PROVIDER = "gemini"


def model_slug(model: str) -> str:
    """A model id usable in a file name (e.g. 'openai/gpt-oss-120b' -> 'openai-gpt-oss-120b')."""
    return model.replace("/", "-")


def run_name(model: str, standard: str) -> str:
    """Result file name of the step-4 run for one standard."""
    return f"w2_dev_s4_verify-{model_slug(model)}_{slug_of(standard)}"


def threshold_file(model: str) -> Path:
    """Where the combined-DEV confidence-threshold table is written."""
    return config.RESULTS_DIR / f"w2_dev_s4_verify-{model_slug(model)}_threshold.json"


def output_files(model: str) -> list[Path]:
    """Every file one scoring writes (besides dev-trials.log): 3 results + the threshold."""
    results = [config.RESULTS_DIR / f"{run_name(model, s)}.json" for s in STANDARDS]
    return [*results, threshold_file(model)]


def refuse_if_scored(model: str) -> None:
    """Stop if any step-4 output already exists, so a scoring is never written twice.

    Scoring again would overwrite the result files and append a second set of
    dev-trials.log lines for the same run. Re-scoring is a deliberate act: the owner
    deletes the files first.
    """
    existing = [path.name for path in output_files(model) if path.exists()]
    if existing:
        raise SystemExit(
            f"STOP: step 4 was already scored ({', '.join(existing)} in "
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
    standard: str, row: dict[str, Any], texts: dict[str, str], provider: str, model: str
) -> dict[str, Any]:
    """One DEV case's work item: prompt, label map, candidate lists and cache file (no call).

    The prompt is built from the topic texts only; the ids stay in "labels" (letter ->
    cre_id), which is never sent. The cache key covers the model, the prompt wording and
    schema, the rendered prompt, the shown ids in order and the settings (llm_cache).
    """
    all_ids = [c for c, _ in row["candidates"]]
    shown_ids = all_ids[:K]
    shown_texts = [texts[c] for c in shown_ids]
    prompt = build_prompt(row["query_text"], shown_texts)
    key = cache_key(provider, model, prompt_template_sha(), prompt, shown_ids, SETTINGS)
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


def make_calls(
    todo: list[dict[str, Any]], provider: str, model: str, args: argparse.Namespace
) -> int:
    """Call the API for uncached items, at most args.max_calls; cache each answer at once.

    Refuses first, before reading the key or building the client, while a shell variable
    could redirect or copy the prompts (refuse_blocked_env). Stops at the first API error,
    keeping every answer cached so far.
    """
    from compliance_mapper.env_file import read_key
    from compliance_mapper.llm_client import KEY_NAMES, make_llm_call

    refuse_blocked_env(os.environ)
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
                f"STOP after {made} answered calls + 1 failed request (a failed request "
                f"still counts against the quota): {type(error).__name__}: {message}"
            ) from None
        made += 1
        record = {
            **response,
            "provider": provider,
            "model": model,
            "prompt_version": PROMPT_VERSION,
            "prompt_template_sha256": prompt_template_sha(),
            "prompt_sha256": sha256_text(item["prompt"]),  # which exact prompt was answered
            "settings": SETTINGS,
            "labels": item["labels"],  # letter -> cre_id; for audit, never sent to the LLM
            "case_id": item["row"]["case_id"],
            "answered_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        write_cached(item["path"], record)
        print(f"{made}/{min(len(todo), args.max_calls)} {item['row']['case_id']}")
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
    """Final order (with position scores), #1 judgement and failure reason for one case.

    The answer names candidates by letter; item["labels"] turns letters back into ids.
    A malformed answer keeps the retriever order and has no #1 judgement (never accepted).
    """
    record = read_cached(item["path"])
    if record is None:
        raise SystemExit(f"{item['row']['case_id']} has no cached answer")
    failure = record["parsing_error"] or check_judgements(record["parsed"], list(item["labels"]))
    if failure:  # keeps the retriever order and is never auto-accepted
        return {"ranked": position_scores(item["all_ids"]), "top": None, "failure": failure}
    judgements = with_cre_ids(record["parsed"]["judgements"], item["labels"])
    order = order_by_verdict(item["all_ids"], judgements)
    return {
        "ranked": position_scores(order),
        "top": top_judgement(order, judgements),
        "failure": None,
    }


def threshold_rows(judged: list[tuple[dict[str, Any], bool]]) -> list[dict[str, Any]]:
    """Coverage and precision of auto-accept at every grid threshold (combined DEV).

    judged: (case judgement, is the #1 a gold topic) per case, for ALL DEV cases. Accepted:
    the #1's verdict is "match" AND its confidence >= threshold (malformed answers never).
    Precision = correct accepted / accepted, with its 95% Wilson score interval
    (verifier.wilson_interval). Coverage = accepted / all DEV cases.
    """
    rows = []
    for threshold in THRESHOLD_GRID:
        accepted = [ok for j, ok in judged if is_accepted(j["top"], threshold)]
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
    mine: list[dict[str, Any]], standard: str, provider: str, model: str, n_failed: int
) -> dict[str, Any]:
    """The run_config written into one standard's step-4 result file."""
    prompts_sha = hashlib.sha256("\n\n".join(it["prompt"] for it in mine).encode()).hexdigest()
    return {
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
        "score_meaning": "1/(position+1) in the final order, a rank code, not a probability; "
        "the final order is verdict, then confidence, then retriever rank for the judged top "
        "10 (the rest after them in retriever order), or the retriever order for a verifier "
        "failure. The LLM confidences are in the cache records (data/processed/llm_cache/)",
    }


def score_standard(
    items: list[dict[str, Any]], standard: str, provider: str, model: str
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
    run_config = run_config_for(mine, standard, provider, model, len(failures))
    name = run_name(model, standard)
    result = run_eval(cases, lookup_search(by_query), standard, K_MAX, name, run_config)
    return result, judged_all, failures


def score_and_write(items: list[dict[str, Any]], provider: str, model: str) -> None:
    """Score all three standards and the threshold table first; only then write them all.

    If any case cannot be scored, nothing is written. If any step-4 output already
    exists, it stops before scoring (refuse_if_scored), so dev-trials.log never gets a
    second set of lines for the same run.
    """
    refuse_if_scored(model)
    results = []
    judged_all: list[tuple[dict[str, Any], bool]] = []
    failures: list[dict[str, Any]] = []
    for standard in STANDARDS:
        result, judged, failed = score_standard(items, standard, provider, model)
        results.append(result)
        judged_all += judged
        failures += failed
    report = threshold_report(judged_all, failures, provider, model, token_totals(items))

    for result in results:
        write_result(result, config.RESULTS_DIR / f"{result['run_name']}.json")
        log_dev_trial(config.RESULTS_DIR, result)
        print(f"{result['run_name']}: recall@5 {result['metrics']['recall@5']:.4f}")
    out = threshold_file(model)
    out.parent.mkdir(parents=True, exist_ok=True)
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
        "rule": "auto-accept = the #1 after verification has verdict match AND confidence "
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


def token_totals(items: list[dict[str, Any]]) -> dict[str, int]:
    """Summed token usage over every cached answer, as reported by the provider."""
    totals = {"input_tokens": 0, "output_tokens": 0}
    for item in items:
        usage = (read_cached(item["path"]) or {}).get("usage") or {}
        for name in totals:
            totals[name] += int(usage.get(name, 0))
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Plan the calls; with --dry-run stop there; else call, cache, and score when complete."""
    args = parse_args(argv)
    if not args.dry_run and args.max_calls is None:
        raise SystemExit("a real run needs --max-calls N (see --dry-run for the count)")
    provider, model = SCORED_PROVIDER, MODELS[SCORED_PROVIDER]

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
    refuse_if_scored(model)  # before any call: answers for a scored run could not be scored
    made = make_calls(todo, provider, model, args) if todo and args.max_calls > 0 else 0
    print(f"API calls made this run: {made}")
    left = sum(1 for it in items if not it["path"].exists())
    if left:
        print(f"{left} DEV cases still have no answer; results NOT written (re-run resumes)")
        return 0
    score_and_write(items, provider, model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
