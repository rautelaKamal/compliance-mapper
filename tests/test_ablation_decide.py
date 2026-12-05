"""The keep/drop/adopt rule of the ablation table, and the threshold verdict line
(EVAL-RULES section 6)."""

from collections.abc import Callable

from scripts.make_ablation import (
    ADDS_COST,
    CWE,
    DECLARED,
    ISO,
    NIST,
    NOT_ADOPTED,
    THRESHOLD_FILES,
    adoption_chain,
    chosen_line,
    decide,
)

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


def test_step_6_is_declared_after_step_5_and_its_row_is_step_6b() -> None:
    # Step 6 (declared 2026-12-05): its runs are step 6b's (the step-5 verifier on the
    # fine-tuned retriever's candidates), with their own threshold file.
    labels = [label for label, *_rest in DECLARED]
    assert labels.index("step 6") == labels.index("step 5") + 1
    runs = {label: step_runs for label, _date, _short, _text, step_runs in DECLARED}["step 6"]
    assert set(runs) == {NIST, ISO, CWE}
    prefix = "w2_dev_s6b_finetuned-abstain-openai-gpt-oss-120b_"
    assert all(name.startswith(prefix) for name in runs.values())
    assert THRESHOLD_FILES["step 6"] == f"{prefix}threshold.json"


def test_step_6_adds_cost_so_only_a_clear_gain_over_step_5_is_adopted() -> None:
    # Step 5 (no cost over step 4) is the reference; step 6b replaces the public model.
    assert "step 6" in ADDS_COST and "step 5" not in ADDS_COST
    for ci_vs_step5, expected in ((TIE, NOT_ADOPTED), (WORSE, "drop"), (BETTER, "keep")):
        asked: list[tuple[str, str]] = []
        ci = fake_ci({("step 5", "step 4"): TIE, ("step 6", "step 5"): ci_vs_step5}, asked)
        chain = adoption_chain(["step 4", "step 5", "step 6"], ci, costly=ADDS_COST)
        assert chain[-1] == ("step 6", expected, "step 5")
        assert asked == [("step 5", "step 4"), ("step 6", "step 5")]
