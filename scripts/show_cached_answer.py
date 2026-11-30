"""Show one cached verifier answer next to the exact prompt that produced it (no calls).

Run: uv run python -m scripts.show_cached_answer            # every cached case (smoke test: 1)
     uv run python -m scripts.show_cached_answer --case "NIST 800-53 v5:AC-11 DEVICE LOCK"

For the owner's review of the smoke call: the exact prompt (rebuilt exactly as the run
built it, and checked against the sha256 stored with the answer), the raw response text,
the parsed answer with each letter mapped back to its topic, whether the answer is
well-formed, the final order, and the response metadata and token usage.
"""

import argparse
import json

from compliance_mapper.llm_cache import read_cached, sha256_text
from compliance_mapper.llm_client import MODELS
from compliance_mapper.verifier import check_judgements, order_by_verdict, with_cre_ids
from scripts.cache_candidates import STANDARDS
from scripts.verify_candidates import SCORED_PROVIDER, build_items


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
    if failure is None and isinstance(parsed, dict):
        all_ids = item["all_ids"]
        assert isinstance(all_ids, list)
        order = order_by_verdict(all_ids, with_cre_ids(parsed["judgements"], labels))
        print(f"final top 5: {order[:5]}")
    print("\n--- RESPONSE METADATA / USAGE ---")
    print(json.dumps(record.get("response_metadata"), indent=2, sort_keys=True))
    print(json.dumps(record.get("usage"), sort_keys=True))


def main() -> int:
    """Show the requested cached case, or every cached case."""
    parser = argparse.ArgumentParser(description="Show cached verifier answers (no calls)")
    parser.add_argument("--case", default=None, help="case id; default: every cached case")
    args = parser.parse_args()
    model = MODELS[SCORED_PROVIDER]
    shown = 0
    for standard in STANDARDS:
        for item in build_items(standard, SCORED_PROVIDER, model):
            if args.case is not None and item["row"]["case_id"] != args.case:
                continue
            record = read_cached(item["path"])
            if record is not None:
                show(item, record)
                shown += 1
    print(f"\n{shown} cached case(s) shown")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
