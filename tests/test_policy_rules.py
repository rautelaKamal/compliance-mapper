"""Format checks for the hand-labelled company-policy rules in policy_rules/rules.jsonl.

These tests only check the shape of the file (ids, keys, label format). They never judge
whether a gold topic is right: that is the owner's call, made before any run.
"""

import json
import re
from pathlib import Path

RULES_PATH = Path(__file__).resolve().parent.parent / "policy_rules" / "rules.jsonl"
EXPECTED_KEYS = {"rule_id", "text", "area", "gold_cre_ids", "labelled_by", "notes"}
CRE_ID = re.compile(r"[0-9]{3}-[0-9]{3}")
RULE_COUNT = 30


def load_rules() -> list[dict[str, object]]:
    """Read rules.jsonl and return one dict per line; fail on blank lines or non-objects."""
    rules: list[dict[str, object]] = []
    for line in RULES_PATH.read_text(encoding="utf-8").splitlines():
        assert line.strip(), "rules.jsonl must not contain blank lines"
        obj = json.loads(line)
        assert isinstance(obj, dict), f"each line must be a JSON object, got: {line}"
        rules.append(obj)
    return rules


def expected_ids() -> list[str]:
    """Return the ids the file must have, in order: P01, P02, ... P30."""
    return [f"P{i:02d}" for i in range(1, RULE_COUNT + 1)]


def test_exactly_thirty_rules() -> None:
    """The set is fixed at 30 rules so results stay comparable across runs."""
    assert len(load_rules()) == RULE_COUNT


def test_ids_are_unique_and_in_order() -> None:
    """Ids must be exactly P01..P30 in file order, which also makes them unique."""
    assert [rule["rule_id"] for rule in load_rules()] == expected_ids()


def test_every_rule_has_exactly_the_six_keys() -> None:
    """No missing and no extra keys, so every reader of the file sees the same fields."""
    for rule in load_rules():
        assert set(rule) == EXPECTED_KEYS, f"{rule.get('rule_id')}: keys are {sorted(rule)}"


def test_texts_are_non_empty_single_line_and_unique() -> None:
    """Each rule text is a real one-line string, and no two rules say the same thing."""
    texts: list[str] = []
    for rule in load_rules():
        text = rule["text"]
        assert isinstance(text, str) and text.strip(), f"{rule['rule_id']}: empty text"
        assert "\n" not in text and "\r" not in text, f"{rule['rule_id']}: text has a line break"
        texts.append(text.strip().casefold())
    assert len(set(texts)) == len(texts), "two rules have the same text"


def test_gold_cre_ids_are_lists_of_cre_ids() -> None:
    """gold_cre_ids is a list (empty until labelled) of ids shaped like 123-456."""
    for rule in load_rules():
        gold = rule["gold_cre_ids"]
        assert isinstance(gold, list), f"{rule['rule_id']}: gold_cre_ids must be a list"
        for cre_id in gold:
            assert isinstance(cre_id, str) and CRE_ID.fullmatch(cre_id), (
                f"{rule['rule_id']}: {cre_id!r} is not a CRE id like 123-456"
            )


def test_labelled_by_is_null_or_a_name() -> None:
    """labelled_by is null before labelling, then a non-empty string naming the labeller."""
    for rule in load_rules():
        who = rule["labelled_by"]
        assert who is None or (isinstance(who, str) and who.strip()), (
            f"{rule['rule_id']}: labelled_by must be null or a non-empty string"
        )
