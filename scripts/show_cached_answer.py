"""Show one cached verifier answer next to the exact prompt that produced it (no calls).

Run: uv run python -m scripts.show_cached_answer            # every cached case (smoke test: 1)
     uv run python -m scripts.show_cached_answer --case "NIST 800-53 v5:AC-11 DEVICE LOCK"
     uv run python -m scripts.show_cached_answer --check    # + the smoke checks; exit 1 on a fail

For the owner's review of the smoke call: the exact prompt (rebuilt exactly as the run
built it, and checked against the sha256 stored with the answer), the raw response text,
the parsed answer with each letter mapped back to its topic, whether the answer is
well-formed, the final order, and the response metadata and token usage.

With --check it also runs the owner's automated smoke checks (smoke_checks) on every
shown case and exits 1 unless at least one case is shown and every check passes. The
overnight run starts the full run only after this passes (fifth amendment, 2026-12-01).
"""

import argparse
import json
from typing import Any

from compliance_mapper.llm_cache import read_cached, sha256_text
from compliance_mapper.llm_client import MODELS
from compliance_mapper.prompt_ids import strip_ids
from compliance_mapper.verifier import (
    LABELS,
    K,
    check_judgements,
    order_by_verdict,
    with_cre_ids,
)
from scripts.cache_candidates import STANDARDS
from scripts.verify_candidates import SCORED_PROVIDER, STEP4, VERIFIER_STEPS, Step, build_items


def show(item: dict[str, object], record: dict[str, object]) -> None:
    """Print one case: prompt, raw response, parsed letters -> topics, check, order."""
    row = item["row"]
    assert isinstance(row, dict)
    prompt = str(item["prompt"])
    same = sha256_text(prompt) == record.get("prompt_sha256")
    print(f"=== {row['case_id']}  (gold: {row['gold_cre_ids']})")
    print(f"prompt sha256 matches the one stored with the answer: {same}")
    print("\n--- EXACT PROMPT ---")
    print(prompt)
    print("\n--- RAW RESPONSE TEXT ---")
    print(record.get("raw_text"))
    print("\n--- PARSED (letter -> topic) ---")
    labels = item["labels"]
    assert isinstance(labels, dict)
    parsed = record.get("parsed")
    failure = record.get("parsing_error") or check_judgements(
        parsed if isinstance(parsed, dict) else None, list(labels)
    )
    if isinstance(parsed, dict):
        for j in parsed["judgements"]:
            topic = labels.get(j["label"], "?")
            print(f"  {j['label']} -> {topic}: {j['verdict']}, confidence {j['confidence']}")
    print(f"well-formed: {failure is None}" + (f" ({failure})" if failure else ""))
    if isinstance(parsed, dict) and "none_fit" in parsed:
        print(f"none_fit: {parsed['none_fit']}")
    if failure is None and isinstance(parsed, dict):
        all_ids = item["all_ids"]
        assert isinstance(all_ids, list)
        order = order_by_verdict(all_ids, with_cre_ids(parsed["judgements"], labels))
        print(f"final top 5: {order[:5]}")
    print("\n--- RESPONSE METADATA / USAGE ---")
    print(json.dumps(record.get("response_metadata"), indent=2, sort_keys=True))
    print(json.dumps(record.get("usage"), sort_keys=True))


def smoke_checks(
    item: dict[str, Any], record: dict[str, Any], step: Step = STEP4
) -> list[tuple[str, bool]]:
    """The owner's automated checks of one cached answer, each as (check, passed).

    1. The prompt rebuilt now has the sha256 stored with the answer (the answer is for
       exactly this prompt).
    2. The answer is well-formed: it parsed, and check_judgements finds nothing wrong.
    3. All K (10) letters A-J were shown, and each was judged exactly once.
    4. No section or control id is left anywhere in the rendered prompt: the id patterns
       (compliance_mapper.prompt_ids) find nothing in it.
    5. Step 5 only: the answer has none_fit as true or false.
    """
    prompt = str(item["prompt"])
    shown = sorted(item["labels"])
    parsed = record.get("parsed")
    answer = parsed if isinstance(parsed, dict) else None
    judged = sorted(j["label"] for j in answer["judgements"]) if answer else []
    _, ids_left = strip_ids(prompt)
    checks = [
        (
            "prompt sha256 matches the stored one",
            sha256_text(prompt) == record.get("prompt_sha256"),
        ),
        (
            "answer well-formed",
            record.get("parsing_error") is None and check_judgements(answer, shown) is None,
        ),
        (f"all {K} letters judged exactly once", shown == list(LABELS[:K]) == judged),
        ("no ids in the prompt", ids_left == []),
    ]
    if step.prompt_version != STEP4.prompt_version:
        none_fit = answer.get("none_fit") if answer else None
        checks.append(("none_fit answered (true or false)", isinstance(none_fit, bool)))
    return checks


def main(argv: list[str] | None = None) -> int:
    """Show the requested cached case, or every cached case; with --check, gate on checks."""
    parser = argparse.ArgumentParser(description="Show cached verifier answers (no calls)")
    parser.add_argument("--case", default=None, help="case id; default: every cached case")
    parser.add_argument(
        "--check",
        action="store_true",
        help="run the smoke checks; exit 1 unless a case is shown and all checks pass",
    )
    parser.add_argument("--step", type=int, choices=sorted(VERIFIER_STEPS), default=4)
    args = parser.parse_args(argv)
    model = MODELS[SCORED_PROVIDER]
    step = VERIFIER_STEPS[args.step]
    shown = 0
    failed = 0
    for standard in STANDARDS:
        for item in build_items(standard, SCORED_PROVIDER, model, step):
            if args.case is not None and item["row"]["case_id"] != args.case:
                continue
            record = read_cached(item["path"])
            if record is not None:
                show(item, record)
                shown += 1
                if args.check:
                    checks = smoke_checks(item, record, step)
                    for check, passed in checks:
                        print(f"check {'PASS' if passed else 'FAIL'}: {check}")
                    failed += not all(passed for _, passed in checks)
    print(f"\n{shown} cached case(s) shown")
    if not args.check:
        return 0
    ok = shown > 0 and failed == 0
    print(f"smoke checks: {'PASS' if ok else 'FAIL'} ({shown - failed} of {shown} case(s) pass)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
