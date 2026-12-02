"""The verifier's pure functions: labels, prompt, answer check, re-ordering, threshold."""

import json
import re
from typing import get_args

import pytest

from compliance_mapper import verifier
from compliance_mapper.verifier import (
    LABELS,
    PRECISION_TARGET,
    Label,
    Verification,
    build_prompt,
    check_judgements,
    choose_threshold,
    is_accepted,
    label_map,
    order_by_verdict,
    prompt_template_sha,
    shown_labels,
    top_judgement,
    wilson_interval,
    with_cre_ids,
)


def j(label: str, verdict: str, confidence: float) -> dict[str, object]:
    """A judgement dict as Verification.model_dump() gives it."""
    return {"label": label, "verdict": verdict, "confidence": confidence}


def test_labels_are_letters_in_retriever_order() -> None:
    assert shown_labels(10) == list("ABCDEFGHIJ")
    assert label_map(["704-530", "111-222"]) == {"A": "704-530", "B": "111-222"}
    for n in (0, 11):
        with pytest.raises(ValueError):
            shown_labels(n)


def test_prompt_shows_letters_and_the_text_without_ids() -> None:
    texts = ["Enforce high entropy\nVerify 64 bits.\nC6", "Logging\nLog it."]
    prompt = build_prompt("All admin logins need an OTP", texts)
    assert "<<<\nAll admin logins need an OTP\n>>>" in prompt
    # the id-only line "C6" is stripped (prompt_ids); every other line is shown unchanged
    assert "Candidate A:\n<<<\nEnforce high entropy\nVerify 64 bits.\n>>>" in prompt
    assert prompt.index("Candidate A:") < prompt.index("Candidate B:\n<<<\nLogging\nLog it.")
    assert "labelled A to B" in prompt
    assert "Return each of the 2 labels (A to B) exactly once" in prompt


def test_prompt_and_schema_never_contain_a_topic_id() -> None:
    ids = ["704-530", "111-222"]
    texts = {"704-530": "Enforce high entropy\nVerify 64 bits.", "111-222": "Logging"}
    prompt = build_prompt("All admin logins need an OTP", [texts[c] for c in ids])
    assert not re.search(r"\d{3}-\d{3}", prompt)
    # the schema is sent as the structured-output format: it must not ask for an id
    assert "cre_id" not in json.dumps(Verification.model_json_schema())


def test_prompt_refuses_more_candidates_than_letters() -> None:
    with pytest.raises(ValueError):
        build_prompt("q", ["t"] * 11)


def test_check_accepts_exactly_one_judgement_per_label() -> None:
    parsed = {"judgements": [j("A", "match", 0.9), j("B", "no_match", 0.1)]}
    assert check_judgements(parsed, ["B", "A"]) is None


@pytest.mark.parametrize(
    ("judgements", "reason"),
    [
        ([j("A", "match", 0.9)], "missing ['B']"),
        ([j("A", "match", 0.9), j("B", "match", 0.1), j("Z", "match", 0.1)], "extra ['Z']"),
        ([j("A", "match", 0.9), j("A", "related", 0.5)], "judged twice"),
        ([j("A", "match", 0.9), j("704-530", "match", 0.1)], "extra ['704-530']"),
    ],
)
def test_check_rejects_missing_extra_and_duplicate_labels(
    judgements: list[dict[str, object]], reason: str
) -> None:
    error = check_judgements({"judgements": judgements}, ["A", "B"])
    assert error is not None and reason in error


def test_check_rejects_no_answer() -> None:
    assert check_judgements(None, ["A"]) == "no parsed answer"


def test_schema_rejects_confidence_outside_0_1_and_unknown_verdicts() -> None:
    with pytest.raises(ValueError):
        Verification.model_validate({"judgements": [j("A", "match", 1.5)]})
    with pytest.raises(ValueError):
        Verification.model_validate({"judgements": [j("A", "maybe", 0.5)]})


def test_label_enum_is_exactly_the_letters_a_to_j() -> None:
    assert "".join(get_args(Label)) == LABELS == "ABCDEFGHIJ"
    # the schema sent to the model lists the letters as an enum
    schema = Verification.model_json_schema()
    assert schema["$defs"]["Judgement"]["properties"]["label"]["enum"] == list(LABELS)


@pytest.mark.parametrize("label", ["K", "Z", "a", "704-530", ""])
def test_schema_rejects_any_label_outside_a_to_j(label: str) -> None:
    with pytest.raises(ValueError):
        Verification.model_validate({"judgements": [j(label, "match", 0.5)]})


def test_check_still_rejects_a_valid_letter_that_was_not_shown() -> None:
    # "J" passes the schema, but only A and B were shown: J is an extra label
    parsed = Verification.model_validate(
        {"judgements": [j("A", "match", 0.9), j("B", "related", 0.5), j("J", "match", 0.9)]}
    ).model_dump()
    error = check_judgements(parsed, ["A", "B"])
    assert error is not None and "extra ['J']" in error


def test_with_cre_ids_turns_letters_back_into_topics() -> None:
    judged = with_cre_ids([j("B", "match", 0.8)], {"A": "704-530", "B": "111-222"})
    assert judged == [{"label": "B", "verdict": "match", "confidence": 0.8, "cre_id": "111-222"}]


def test_order_by_verdict_then_confidence_then_retriever_rank() -> None:
    retriever = ["r1", "r2", "r3", "r4", "r5"]  # r5 was not shown (beyond K)
    labels = label_map(retriever[:4])  # A=r1, B=r2, C=r3, D=r4
    answer = [
        j("A", "no_match", 0.9),
        j("B", "related", 0.8),
        j("C", "match", 0.6),
        j("D", "match", 0.6),  # ties C on verdict and confidence -> retriever order
    ]
    order = order_by_verdict(retriever, with_cre_ids(answer, labels))
    assert order == ["r3", "r4", "r2", "r1", "r5"]


def test_confidence_orders_only_the_match_group() -> None:
    # Seventh amendment: inside "match", higher confidence first; related and no_match
    # keep the retriever's order whatever their confidence.
    retriever = ["r1", "r2", "r3", "r4", "r5", "r6"]
    labels = label_map(retriever)
    answer = [
        j("A", "no_match", 0.2),
        j("B", "related", 0.3),
        j("C", "match", 0.5),
        j("D", "related", 0.9),  # higher than B, but B is earlier in the retriever
        j("E", "match", 0.9),  # higher than C: first
        j("F", "no_match", 0.99),  # "surely not": must NOT jump ahead of A
    ]
    order = order_by_verdict(retriever, with_cre_ids(answer, labels))
    assert order == ["r5", "r3", "r2", "r4", "r1", "r6"]


def test_groq_smoke_answer_no_match_keeps_retriever_order() -> None:
    # The Groq smoke answer (NIST AC-11, 2026-12-02), letters A-J = retriever ranks 1-10.
    retriever = [f"r{n}" for n in range(1, 13)]  # r11, r12: not shown (beyond K)
    labels = label_map(retriever[:10])
    verdicts = {"A": ("related", 0.6), "F": ("match", 0.95), "E": ("no_match", 0.85)}
    confidences = {"B": 0.95, "C": 0.9, "D": 0.9, "G": 0.9, "H": 0.9, "I": 0.9, "J": 0.9}
    answer = [
        j(label, *verdicts.get(label, ("no_match", confidences.get(label, 0.0))))
        for label in "ABCDEFGHIJ"
    ]
    order = order_by_verdict(retriever, with_cre_ids(answer, labels))
    # match F, related A, then every no_match in retriever order, then the unshown ones.
    # B stays #3 only because it is also the retriever's best no_match; E (no_match 0.85,
    # retriever #5) moves up from #10 (old rule: no_match sorted by confidence) to #6.
    assert order == ["r6", "r1", "r2", "r3", "r4", "r5", "r7", "r8", "r9", "r10", "r11", "r12"]
    assert order.index("r5") == 5


def test_accept_needs_match_and_confidence_at_or_above_threshold() -> None:
    assert is_accepted({"verdict": "match", "confidence": 0.7}, 0.7)
    assert not is_accepted({"verdict": "match", "confidence": 0.69}, 0.7)
    assert not is_accepted(None, 0.5)  # a malformed answer is never auto-accepted


@pytest.mark.parametrize("verdict", ["no_match", "related"])
def test_a_confident_non_match_is_never_auto_accepted(verdict: str) -> None:
    # Owner's correction (2026-11-30, before any call): a confident "no match" must never
    # be auto-accepted, at any threshold.
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9):
        assert not is_accepted({"verdict": verdict, "confidence": 1.0}, threshold)


def test_top_judgement_is_the_first_after_reordering() -> None:
    answer = [j("A", "related", 0.9), j("B", "match", 0.4)]
    judgements = with_cre_ids(answer, label_map(["a", "b"]))
    order = order_by_verdict(["a", "b"], judgements)
    assert top_judgement(order, judgements)["cre_id"] == "b"


def test_template_sha_changes_with_wording_version_or_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = prompt_template_sha()
    assert base == prompt_template_sha()
    v4 = prompt_template_sha(verifier.PROMPT_VERSION_ABSTAIN)
    monkeypatch.setattr(verifier, "ANSWER_RULES", verifier.ANSWER_RULES + " Be brief.")
    wording = prompt_template_sha()
    monkeypatch.setattr(verifier.Verification, "model_json_schema", lambda: {"x": 1})
    schema = prompt_template_sha()
    assert len({base, v4, wording, schema}) == 4


def test_v3_template_sha_is_still_the_scored_step_4_value() -> None:
    """Adding v4 must not change v3: step 4's 254 cached answers are found by this key."""
    assert prompt_template_sha() == (
        "c7f7e82e9749548cdeff5cb7c2349bcc4f58028c5b26e2b5919a33b7ba80ec3b"
    )


def test_v4_prompt_is_v3_plus_exactly_the_none_fit_instruction() -> None:
    texts = ["Topic one\nlinked text", "Topic two"]
    v3 = build_prompt("Admins need an OTP", texts)
    v4 = build_prompt("Admins need an OTP", texts, verifier.PROMPT_VERSION_ABSTAIN)
    assert v4 == v3 + "\n" + verifier.NONE_FIT_RULE


def test_v4_schema_adds_only_a_required_none_fit_boolean() -> None:
    v3 = verifier.Verification.model_json_schema()
    v4 = verifier.VerificationAbstain.model_json_schema()
    assert v4["title"] == v3["title"]
    assert v4["properties"]["none_fit"] == {"title": "None Fit", "type": "boolean"}
    assert set(v4["properties"]) - set(v3["properties"]) == {"none_fit"}
    assert set(v4["required"]) == {"judgements", "none_fit"}


@pytest.mark.parametrize(
    ("none_fit", "verdict", "confidence", "accepted"),
    [
        (False, "match", 0.9, True),
        (None, "match", 0.9, True),  # a step-4 answer: the step-4 rule
        (True, "match", 0.95, False),  # the model says nothing fits: always review
        (False, "related", 0.95, False),
        (False, "match", 0.4, False),
    ],
)
def test_step_5_auto_accept_needs_none_fit_false(
    none_fit: bool | None, verdict: str, confidence: float, accepted: bool
) -> None:
    top = {"verdict": verdict, "confidence": confidence}
    assert verifier.is_auto_accepted(top, none_fit, 0.5) is accepted


def row(threshold: float, ci: list[float] | None) -> dict[str, object]:
    """One threshold-grid row with only the fields choose_threshold reads."""
    return {"threshold": threshold, "precision_ci": ci}


def test_choose_lowest_threshold_whose_ci_lower_bound_reaches_target() -> None:
    rows = [row(0.5, [0.55, 0.8]), row(0.6, [0.70, 0.9]), row(0.7, [0.75, 0.95])]
    assert choose_threshold(rows, 0.70) == 0.6


def test_no_threshold_reaches_target_gives_none() -> None:
    rows = [row(0.5, [0.4, 0.7]), row(0.9, None)]  # nothing accepted at 0.9
    assert choose_threshold(rows, 0.70) is None


def test_wilson_3_of_3_is_far_from_certain_and_cannot_pass_the_target() -> None:
    # a percentile bootstrap over [1, 1, 1] would say [1.0, 1.0]
    low, high = wilson_interval(3, 3)
    assert low == pytest.approx(0.4385, abs=1e-4)
    assert high == 1.0
    assert low < PRECISION_TARGET
    assert choose_threshold([row(0.9, [low, high])], PRECISION_TARGET) is None


def test_wilson_10_of_10() -> None:
    low, high = wilson_interval(10, 10)
    assert low == pytest.approx(0.7225, abs=1e-4)
    assert high == 1.0


def test_wilson_0_successes_starts_at_exactly_0() -> None:
    # with p = 0 the upper bound simplifies to z^2 / (n + z^2) = 3.8416 / 13.8416
    low, high = wilson_interval(0, 10)
    assert low == 0.0  # float rounding would give -3e-17 without the clamp
    assert high == pytest.approx(3.8416 / 13.8416)


def test_wilson_7_of_10_matches_a_hand_calculation() -> None:
    # p = 0.7, z^2 = 1.96^2 = 3.8416, z^2/n = 0.38416, denominator = 1.38416
    # centre = (0.7 + 0.19208) / 1.38416 = 0.64449
    # half   = 1.96 / 1.38416 * sqrt(0.7*0.3/10 + 3.8416/400)
    #        = 1.41602 * sqrt(0.021 + 0.009604) = 1.41602 * 0.17494 = 0.24772
    # interval = [0.64449 - 0.24772, 0.64449 + 0.24772] = [0.39677, 0.89221]
    low, high = wilson_interval(7, 10)
    assert low == pytest.approx(0.39677, abs=1e-5)
    assert high == pytest.approx(0.89221, abs=1e-5)


@pytest.mark.parametrize(("successes", "n"), [(0, 0), (-1, 3), (4, 3)])
def test_wilson_refuses_impossible_counts(successes: int, n: int) -> None:
    with pytest.raises(ValueError):
        wilson_interval(successes, n)
