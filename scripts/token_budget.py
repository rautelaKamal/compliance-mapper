"""Print a scored verifier run's average LLM tokens per mapping, and how many mappings a
provider's token limits allow at that average (docs/DEPLOY.md, section 2).

The token totals and the case count come from the run's threshold file (written by
scripts.verify_candidates). The limits are command-line arguments, copied from the
provider's own limits page, so the numbers they give are only as current as that page.
Reads one JSON file; no database, no network.

Usage:
  uv run python -m scripts.token_budget \\
      results/w2_dev_s4_verify-openai-gpt-oss-120b_threshold.json \\
      --tokens-per-day 200000 --tokens-per-minute 8000
"""

import argparse
import json
from pathlib import Path
from typing import Any


def average_tokens(threshold: dict[str, Any]) -> tuple[float, float]:
    """Average input and output tokens per answered case (output includes reasoning)."""
    n_cases = int(threshold["n_cases"])
    tokens = threshold["tokens"]
    return tokens["input_tokens"] / n_cases, tokens["output_tokens"] / n_cases


def mappings_within(limit: int, tokens_per_mapping: float) -> int:
    """How many whole mappings fit in a token limit at the given average size."""
    return int(limit // tokens_per_mapping)


def report_lines(threshold: dict[str, Any], per_day: int, per_minute: int) -> list[str]:
    """The averages and the two limits, as Markdown lines."""
    avg_in, avg_out = average_tokens(threshold)
    per_mapping = avg_in + avg_out
    tokens = threshold["tokens"]
    return [
        f"- run: {threshold['llm_provider']} {threshold['llm_model']}, "
        f"{threshold['n_cases']} answered cases ({threshold['set']})",
        f"- totals: {tokens['input_tokens']:,} input, {tokens['output_tokens']:,} output "
        f"({tokens['thinking_tokens']:,} of it reasoning)",
        f"- per mapping: {per_mapping:,.0f} tokens ({avg_in:,.0f} in + {avg_out:,.0f} out)",
        f"- {per_day:,} tokens/day allow {mappings_within(per_day, per_mapping):,} mappings",
        f"- {per_minute:,} tokens/minute allow {mappings_within(per_minute, per_mapping):,}"
        " mappings",
    ]


def main() -> None:
    """Read the threshold file named on the command line and print the report."""
    parser = argparse.ArgumentParser(description="LLM tokens per mapping, against limits")
    parser.add_argument("threshold_file", type=Path, help="a results/*_threshold.json file")
    parser.add_argument("--tokens-per-day", type=int, required=True)
    parser.add_argument("--tokens-per-minute", type=int, required=True)
    args = parser.parse_args()
    threshold = json.loads(args.threshold_file.read_text(encoding="utf-8"))
    print(f"Token budget from {args.threshold_file} (made by scripts/token_budget.py)\n")
    print("\n".join(report_lines(threshold, args.tokens_per_day, args.tokens_per_minute)))


if __name__ == "__main__":
    main()
