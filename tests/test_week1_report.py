"""Tests for the week-1 report helpers, on a hand-drawn topic tree.

Tree used below:
    R
    ├── A
    │   ├── A1
    │   └── A2
    └── B
"""

from typing import Any

from compliance_mapper.week1_report import (
    Parents,
    ancestors,
    closest_relation,
    count_tree_near_misses,
    tree_relation,
    worst_misses,
)

TREE: Parents = {"R": [], "A": ["R"], "B": ["R"], "A1": ["A"], "A2": ["A"], "X": []}


def case(case_id: str, gold: list[str], retrieved: list[tuple[str, float]], hit: int | None) -> Any:
    """Build one result-file case dict."""
    return {
        "case_id": case_id,
        "gold_cre_ids": gold,
        "retrieved": [list(r) for r in retrieved],
        "first_hit_rank": hit,
    }


def test_ancestors_walks_all_the_way_up() -> None:
    assert ancestors("A1", TREE) == {"A", "R"}
    assert ancestors("R", TREE) == set()


def test_tree_relation_each_kind() -> None:
    assert tree_relation("A1", "A1", TREE) == "same"
    assert tree_relation("A1", "A", TREE) == "below gold"  # A1 is A's child
    assert tree_relation("R", "A1", TREE) == "above gold"  # R is A1's grandparent
    assert tree_relation("A1", "A2", TREE) == "sibling"  # both under A
    assert tree_relation("X", "A", TREE) == "unrelated"


def test_closest_relation_prefers_the_closest_gold() -> None:
    # A1 vs golds {B, A}: sibling-of-nothing with B (B's parent R, A1's parent A) ->
    # unrelated; below A -> "below gold" wins.
    assert closest_relation("A1", ["B", "A"], TREE) == "below gold"


def test_worst_misses_orders_by_top1_score_and_skips_hits() -> None:
    cases = [
        case("c1", ["A"], [("B", 0.50)], None),
        case("c2", ["A"], [("A", 0.90)], 1),  # a hit: never a "miss"
        case("c3", ["A"], [("X", 0.70)], None),
        case("c4", ["A"], [("B", 0.70)], None),  # ties c3 on score -> case_id order
    ]
    assert [c["case_id"] for c in worst_misses(cases, 2)] == ["c3", "c4"]


def test_count_tree_near_misses() -> None:
    cases = [
        case("c1", ["A"], [("X", 0.9), ("A1", 0.8)], None),  # A1 below gold -> near
        case("c2", ["A"], [("X", 0.9)], None),  # unrelated only -> not near
        case("c3", ["A"], [("A", 0.9)], 1),  # a hit, not counted
    ]
    assert count_tree_near_misses(cases, TREE) == 1
