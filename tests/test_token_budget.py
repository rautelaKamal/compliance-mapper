"""Tests for scripts/token_budget.py (pure arithmetic on a threshold file's fields)."""

from scripts.token_budget import average_tokens, mappings_within, report_lines

THRESHOLD = {
    "llm_provider": "groq",
    "llm_model": "m",
    "n_cases": 4,
    "set": "combined DEV",
    "tokens": {"input_tokens": 4_000, "output_tokens": 2_000, "thinking_tokens": 1_500},
}


def test_average_tokens_divides_the_totals_by_the_answered_cases() -> None:
    """4,000 input and 2,000 output tokens over 4 cases are 1,000 in and 500 out each."""
    assert average_tokens(THRESHOLD) == (1_000.0, 500.0)


def test_mappings_within_counts_whole_mappings_only() -> None:
    """A limit fits only whole mappings: 3,000 / 1,500 is 2, and 2,999 / 1,500 is 1."""
    assert mappings_within(3_000, 1_500.0) == 2
    assert mappings_within(2_999, 1_500.0) == 1


def test_report_lines_show_the_averages_and_both_limits() -> None:
    """The report states the per-mapping size and what each limit allows."""
    lines = report_lines(THRESHOLD, per_day=15_000, per_minute=3_000)
    assert "- per mapping: 1,500 tokens (1,000 in + 500 out)" in lines
    assert "- 15,000 tokens/day allow 10 mappings" in lines
    assert "- 3,000 tokens/minute allow 2 mappings" in lines
