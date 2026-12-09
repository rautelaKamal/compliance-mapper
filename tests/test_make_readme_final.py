"""The README's step-by-step TEST summary (scripts/make_readme_final.py) on made-up results.

It reuses the made-up DEV and TEST files of tests/test_make_test_report.py: on DEV step 6
(step 6b's runs) hits every case and the other steps miss every one; on TEST every step
misses. So DEV and TEST disagree there, and the block must say so.
"""

from pathlib import Path
from typing import Any

from scripts import make_readme_final
from tests.test_make_test_report import repo, threshold_report

__all__ = ["repo"]  # the fixture, imported so pytest finds it here


def test_main_writes_only_its_readme_block(repo: Path) -> None:
    readme = repo / "README.md"
    start, end = make_readme_final.README_START, make_readme_final.README_END
    readme.write_text(f"top\n{start}\nnot summarized yet\n{end}\nbottom\n")
    assert make_readme_final.main() == 0
    text = readme.read_text()
    assert text.startswith("top\n") and text.endswith("bottom\n")
    assert "not summarized yet" not in text
    assert "**From the baseline to step 6b, recall@5 on TEST** (combined: 12 cases)" in text
    assert "| step 1b | 0.0000 [0.000, 0.000] |" in text
    assert "| +0.0000 [+0.000, +0.000] no clear difference |" in text
    # step 6b vs step 1b: an improvement on DEV, not on TEST
    assert "| step 6b | 1.0000 [1.000, 1.000] | 0.0000 [0.000, 0.000] | improvement " in text
    assert "**DEV and TEST disagree:** only 1 of 3 paired recall@5 verdicts" in text
    assert "different on TEST: step 6b vs baseline, step 6b vs step 1b" in text
    assert "step 5 was not run on TEST, as declared" in text
    assert "**Auto-accept stays off, and TEST agrees.**" in text


def test_the_best_test_row_is_quoted_with_the_dev_choice() -> None:
    line = make_readme_final.auto_accept_summary(threshold_report(None))
    assert "the best row is threshold 0.5: precision 0.5000 [0.190, 0.810]" in line
    assert "at coverage 0.5000 (6 of 12 cases); its CI lower bound is still below" in line


def test_a_test_row_above_the_target_chooses_nothing() -> None:
    report: dict[str, Any] = threshold_report(None)
    report["grid"][0]["precision_ci"] = [0.75, 0.9]
    line = make_readme_final.auto_accept_summary(report)
    assert line.startswith("**Auto-accept stays off; TEST alone would have reached the target")
    assert "which chooses nothing" in line


def test_a_threshold_chosen_on_dev_is_quoted_with_its_test_row() -> None:
    line = make_readme_final.auto_accept_summary(threshold_report(0.5))
    assert line.startswith("**Auto-accept threshold (chosen on DEV): 0.5.** On TEST it")
    assert "auto-accepts 6 of 12 cases (coverage 0.5000)" in line
