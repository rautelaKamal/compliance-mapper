"""The verifier's pure functions: prompt, answer check, re-ordering, threshold."""

import pytest

from compliance_mapper.verifier import (
    Candidate,
    Verification,
    build_prompt,
    candidate_from_index_text,
    check_judgements,
    choose_threshold,
    is_accepted,
    order_by_verdict,
    top_judgement,
)


def j(cre_id: str, verdict: str, confidence: float) -> dict[str, object]:
    """A judgement dict as Verification.model_dump() gives it."""
    return {"cre_id": cre_id, "verdict": verdict, "confidence": confidence}


def test_candidate_splits_name_from_linked_text() -> None:
    c = candidate_from_index_text("704-530", "Enforce high entropy\nVerify 64 bits.\nC6")
    assert c == Candidate("704-530", "Enforce high entropy", "Verify 64 bits.\nC6")
    assert candidate_from_index_text("1", "Name only").linked_text == ""


def test_prompt_lists_every_candidate_in_order_and_fences_text() -> None:
    prompt = build_prompt(
        "All admin logins need an OTP",
        [Candidate("a-1", "MFA", "Use MFA."), Candidate("b-2", "Logging", "")],
    )
    assert prompt.index("[1] id: a-1") < prompt.index("[2] id: b-2")
    assert "<<<\nAll admin logins need an OTP\n>>>" in prompt
    assert "(none)" in prompt  # empty linked text is shown as (none)
    assert "Return each of the 2 ids exactly once" in prompt


def test_check_accepts_exactly_one_judgement_per_candidate() -> None:
    parsed = {"judgements": [j("a", "match", 0.9), j("b", "no_match", 0.1)]}
    assert check_judgements(parsed, ["b", "a"]) is None


@pytest.mark.parametrize(
    ("judgements", "reason"),
    [
        ([j("a", "match", 0.9)], "missing ['b']"),
        ([j("a", "match", 0.9), j("b", "match", 0.1), j("z", "match", 0.1)], "extra ['z']"),
        ([j("a", "match", 0.9), j("a", "related", 0.5)], "judged twice"),
    ],
)
def test_check_rejects_missing_extra_and_duplicate_ids(
    judgements: list[dict[str, object]], reason: str
) -> None:
    error = check_judgements({"judgements": judgements}, ["a", "b"])
    assert error is not None and reason in error


def test_check_rejects_no_answer() -> None:
    assert check_judgements(None, ["a"]) == "no parsed answer"


def test_schema_rejects_confidence_outside_0_1_and_unknown_verdicts() -> None:
    with pytest.raises(ValueError):
        Verification.model_validate({"judgements": [j("a", "match", 1.5)]})
    with pytest.raises(ValueError):
        Verification.model_validate({"judgements": [j("a", "maybe", 0.5)]})


def test_order_by_verdict_then_confidence_then_retriever_rank() -> None:
    retriever = ["r1", "r2", "r3", "r4", "r5"]  # r5 was not judged (beyond K)
    judgements = [
        j("r1", "no_match", 0.9),
        j("r2", "related", 0.8),
        j("r3", "match", 0.6),
        j("r4", "match", 0.6),  # ties r3 on verdict and confidence -> retriever order
    ]
    assert order_by_verdict(retriever, judgements) == ["r3", "r4", "r2", "r1", "r5"]


def test_accept_needs_match_and_confidence_at_or_above_threshold() -> None:
    assert is_accepted(j("a", "match", 0.7), 0.7)
    assert not is_accepted(j("a", "match", 0.69), 0.7)
    assert not is_accepted(j("a", "related", 0.99), 0.5)
    assert not is_accepted(None, 0.5)  # a verifier failure is never auto-accepted


def test_top_judgement_is_the_first_after_reordering() -> None:
    judgements = [j("a", "related", 0.9), j("b", "match", 0.4)]
    order = order_by_verdict(["a", "b"], judgements)
    assert top_judgement(order, judgements)["cre_id"] == "b"


def row(threshold: float, ci: list[float] | None) -> dict[str, object]:
    """One threshold-grid row with only the fields choose_threshold reads."""
    return {"threshold": threshold, "precision_ci": ci}


def test_choose_lowest_threshold_whose_ci_lower_bound_reaches_target() -> None:
    rows = [row(0.5, [0.55, 0.8]), row(0.6, [0.70, 0.9]), row(0.7, [0.75, 0.95])]
    assert choose_threshold(rows, 0.70) == 0.6


def test_no_threshold_reaches_target_gives_none() -> None:
    rows = [row(0.5, [0.4, 0.7]), row(0.9, None)]  # nothing accepted at 0.9
    assert choose_threshold(rows, 0.70) is None
