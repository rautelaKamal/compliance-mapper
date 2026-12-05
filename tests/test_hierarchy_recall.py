"""Hierarchy-aware recall@k (secondary metric, step 6) and the direct-neighbour map it uses.

Tree used by most tests (child -> parents):
    root
    ├── a          (a's children: a1, a2)
    │   ├── a1     (a1's child: a1x)
    │   │   └── a1x
    │   └── a2
    └── b
"""

from pathlib import Path

import pytest

from compliance_mapper.metrics import direct_neighbours, hierarchy_recall_at_k, recall_at_k
from compliance_mapper.records import read_topics

TINY = Path(__file__).parent / "fixtures" / "tiny"

PARENTS = {
    "root": [],
    "a": ["root"],
    "b": ["root"],
    "a1": ["a"],
    "a2": ["a"],
    "a1x": ["a1"],
}


def test_neighbours_are_direct_parents_and_children_only() -> None:
    n = direct_neighbours(PARENTS)
    assert n["a1"] == {"a", "a1x"}  # its parent and its child
    assert n["a"] == {"root", "a1", "a2"}
    assert n["root"] == {"a", "b"}
    assert n["a1x"] == {"a1"}  # not its grandparent a
    assert "a2" not in n["a1"]  # a sibling is not a neighbour
    assert "root" not in n["a1"]  # nor a grandparent


def test_neighbours_include_a_parent_that_is_not_a_key_and_ignore_self_links() -> None:
    n = direct_neighbours({"c": ["p", "c"]})
    assert n == {"c": {"p"}, "p": {"c"}}


def test_the_gold_topic_itself_counts() -> None:
    n = direct_neighbours(PARENTS)
    assert hierarchy_recall_at_k(["x", "a1"], ["a1"], 5, n) == 1.0


def test_a_direct_parent_or_child_in_the_top_k_counts() -> None:
    n = direct_neighbours(PARENTS)
    assert hierarchy_recall_at_k(["x", "a"], ["a1"], 5, n) == 1.0  # parent
    assert hierarchy_recall_at_k(["a1x"], ["a1"], 5, n) == 1.0  # child


def test_grandparents_grandchildren_and_siblings_do_not_count() -> None:
    n = direct_neighbours(PARENTS)
    assert hierarchy_recall_at_k(["root"], ["a1"], 5, n) == 0.0  # grandparent
    assert hierarchy_recall_at_k(["a1x"], ["a"], 5, n) == 0.0  # grandchild
    assert hierarchy_recall_at_k(["a2"], ["a1"], 5, n) == 0.0  # sibling


def test_only_the_top_k_is_looked_at() -> None:
    n = direct_neighbours(PARENTS)
    retrieved = ["x1", "x2", "x3", "x4", "x5", "a"]
    assert hierarchy_recall_at_k(retrieved, ["a1"], 5, n) == 0.0
    assert hierarchy_recall_at_k(retrieved, ["a1"], 6, n) == 1.0


def test_per_case_value_is_found_gold_over_all_gold() -> None:
    n = direct_neighbours(PARENTS)
    # b is found through nothing; a1 through its parent a.
    assert hierarchy_recall_at_k(["a"], ["a1", "b"], 5, n) == 0.5
    # One retrieved topic can find several gold topics: a is the parent of a1 and a2.
    assert hierarchy_recall_at_k(["a"], ["a1", "a2"], 5, n) == 1.0


def test_a_gold_topic_missing_from_the_tree_counts_only_itself() -> None:
    n = direct_neighbours(PARENTS)
    assert hierarchy_recall_at_k(["zzz"], ["zzz"], 5, n) == 1.0
    assert hierarchy_recall_at_k(["a"], ["zzz"], 5, n) == 0.0


def test_never_lower_than_strict_recall() -> None:
    n = direct_neighbours(PARENTS)
    lists = [["a", "b"], ["a1x", "x"], ["x", "y"], ["root", "a2", "a1"], []]
    golds = [["a1"], ["a", "b"], ["root"], ["a1x", "a2"]]
    for retrieved in lists:
        for gold in golds:
            for k in (1, 2, 5):
                strict = recall_at_k(retrieved, gold, k)
                assert hierarchy_recall_at_k(retrieved, gold, k, n) >= strict


def test_empty_gold_and_bad_k_are_refused_like_strict_recall() -> None:
    n = direct_neighbours(PARENTS)
    with pytest.raises(ValueError, match="gold_ids is empty"):
        hierarchy_recall_at_k(["a"], [], 5, n)
    with pytest.raises(ValueError, match="k must be at least 1"):
        hierarchy_recall_at_k(["a"], ["a"], 0, n)


def test_built_from_the_topic_records_parent_ids() -> None:
    topics = read_topics(TINY / "topics.jsonl")
    n = direct_neighbours({t.cre_id: t.parent_cre_ids for t in topics})
    assert n["100-001"] == {"100-002"}  # Authentication contains Multi-factor authentication
    assert n["200-002"] == {"200-001"}
    assert n["300-001"] == set()  # Related links (to 200-002) are not tree links
    assert hierarchy_recall_at_k(["100-001"], ["100-002"], 5, n) == 1.0
