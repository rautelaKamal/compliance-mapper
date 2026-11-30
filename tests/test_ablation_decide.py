"""The keep/drop/adopt rule of the ablation table (EVAL-RULES section 6)."""

from scripts.make_ablation import NOT_ADOPTED, decide


def test_clearly_worse_is_dropped_even_without_cost() -> None:
    assert decide(-0.145, -0.034, adds_cost=False) == "drop"


def test_tie_that_adds_cost_is_not_adopted() -> None:
    # Step 3b: -0.005 [-0.043, +0.034] vs step 1b, adds a second model.
    assert decide(-0.043, 0.034, adds_cost=True) == NOT_ADOPTED


def test_tie_without_cost_is_kept() -> None:
    assert decide(-0.026, 0.064, adds_cost=False) == "keep"


def test_clear_improvement_with_cost_is_kept() -> None:
    assert decide(0.020, 0.098, adds_cost=True) == "keep"
