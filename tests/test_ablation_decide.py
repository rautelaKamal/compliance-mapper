"""The keep/drop/adopt rule of the ablation table, and the threshold verdict line
(EVAL-RULES section 6)."""

from collections.abc import Callable

from scripts.make_ablation import ADDS_COST, NOT_ADOPTED, adoption_chain, chosen_line, decide

TIE = (-0.03, 0.05)  # CI includes zero
WORSE = (-0.15, -0.03)  # CI entirely below zero
BETTER = (0.02, 0.10)  # CI entirely above zero


def fake_ci(
    cis: dict[tuple[str, str], tuple[float, float]], asked: list[tuple[str, str]]
) -> Callable[[str, str], tuple[float, float]]:
    """A CI function that knows only the given (step, reference) pairs and records each
    question, so a comparison with the wrong reference fails with a KeyError."""

    def ci_vs(label: str, reference: str) -> tuple[float, float]:
        asked.append((label, reference))
        return cis[(label, reference)]

    return ci_vs


def test_clearly_worse_is_dropped_even_without_cost() -> None:
    assert decide(-0.145, -0.034, adds_cost=False) == "drop"


def test_tie_that_adds_cost_is_not_adopted() -> None:
    # Step 3b: -0.005 [-0.043, +0.034] vs step 1b, adds a second model.
    assert decide(-0.043, 0.034, adds_cost=True) == NOT_ADOPTED


def test_tie_without_cost_is_kept() -> None:
    assert decide(-0.026, 0.064, adds_cost=False) == "keep"


def test_clear_improvement_with_cost_is_kept() -> None:
    assert decide(0.020, 0.098, adds_cost=True) == "keep"


def test_step_1_adds_cost_so_its_tie_with_the_baseline_is_not_adopted() -> None:
    # Step 1 vs the baseline: +0.020 [-0.026, +0.064]; it adds a full-text query + fusion.
    assert decide(-0.026, 0.064, adds_cost="step 1" in ADDS_COST) == NOT_ADOPTED


def test_not_adopted_step_is_never_the_next_reference() -> None:
    asked: list[tuple[str, str]] = []
    ci = fake_ci({("s1", "base"): TIE, ("s2", "base"): BETTER}, asked)
    chain = adoption_chain(["base", "s1", "s2"], ci, costly={"s1"})
    assert chain == [
        ("base", "baseline", None),
        ("s1", NOT_ADOPTED, "base"),
        ("s2", "keep", "base"),
    ]
    assert asked == [("s1", "base"), ("s2", "base")]


def test_dropped_step_is_never_the_next_reference() -> None:
    asked: list[tuple[str, str]] = []
    ci = fake_ci({("s1", "base"): WORSE, ("s2", "base"): TIE}, asked)
    chain = adoption_chain(["base", "s1", "s2"], ci, costly=set())
    assert chain == [("base", "baseline", None), ("s1", "drop", "base"), ("s2", "keep", "base")]
    assert asked == [("s1", "base"), ("s2", "base")]


def test_kept_step_becomes_the_next_reference() -> None:
    asked: list[tuple[str, str]] = []
    ci = fake_ci({("s1", "base"): BETTER, ("s2", "s1"): TIE, ("s3", "s1"): WORSE}, asked)
    chain = adoption_chain(["base", "s1", "s2", "s3"], ci, costly={"s1", "s2"})
    assert chain == [
        ("base", "baseline", None),
        ("s1", "keep", "base"),
        ("s2", NOT_ADOPTED, "s1"),
        ("s3", "drop", "s1"),
    ]
    assert asked == [("s1", "base"), ("s2", "s1"), ("s3", "s1")]


def test_tie_without_cost_is_kept_and_becomes_the_reference() -> None:
    asked: list[tuple[str, str]] = []
    ci = fake_ci({("s1", "base"): TIE, ("s2", "s1"): TIE}, asked)
    chain = adoption_chain(["base", "s1", "s2"], ci, costly=set())
    assert [reference for _label, _decision, reference in chain] == [None, "base", "s1"]


def test_chosen_threshold_line_shows_its_coverage() -> None:
    report = {
        "chosen_threshold": 0.7,
        "precision_target": 0.7,
        "n_cases": 4,
        "grid": [
            {
                "threshold": 0.5,
                "accepted": 3,
                "coverage": 0.75,
                "precision": 0.5,
                "precision_ci": [0.2, 0.8],
            },
            {
                "threshold": 0.7,
                "accepted": 1,
                "coverage": 0.25,
                "precision": 1.0,
                "precision_ci": [0.75, 1.0],
            },
        ],
    }
    line = chosen_line(report)
    assert "**Chosen threshold: 0.7** (coverage 0.2500: 1 of 4 cases auto-accepted" in line
    assert "precision 1.0000 [0.750, 1.000], 95% Wilson CI" in line
