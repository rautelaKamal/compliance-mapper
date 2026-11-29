"""Unit tests for compliance_mapper.metrics on small examples worked out by hand.

Each test writes its arithmetic next to the assertion, so a reader can check the expected
number with pen and paper.
"""

import pytest

from compliance_mapper.metrics import (
    first_hit_rank,
    mean,
    mean_recall_at_k,
    mean_reciprocal_rank,
    rank_results,
    recall_at_k,
    reciprocal_rank,
)


def test_single_gold_found_at_rank_3() -> None:
    # gold={b}, retrieved=[x, y, b, z, w]: b is at rank 3.
    # recall@1 = 0/1 = 0, recall@5 = 1/1 = 1, first hit rank = 3, RR = 1/3.
    retrieved = ["x", "y", "b", "z", "w"]
    gold = ["b"]
    assert recall_at_k(retrieved, gold, 1) == 0.0
    assert recall_at_k(retrieved, gold, 5) == 1.0
    assert first_hit_rank(retrieved, gold, 10) == 3
    assert reciprocal_rank(retrieved, gold, 10) == pytest.approx(1 / 3)


def test_multiple_gold_topics() -> None:
    # gold={a, b}, retrieved=[x, y, b, z, w]: only b is found, at rank 3.
    # recall@1 = 0/2 = 0, recall@3 = 1/2 = 0.5, recall@5 = 1/2 = 0.5, RR = 1/3.
    retrieved = ["x", "y", "b", "z", "w"]
    gold = ["a", "b"]
    assert recall_at_k(retrieved, gold, 1) == 0.0
    assert recall_at_k(retrieved, gold, 3) == 0.5
    assert recall_at_k(retrieved, gold, 5) == 0.5
    assert reciprocal_rank(retrieved, gold, 10) == pytest.approx(1 / 3)


def test_multiple_gold_topics_both_found() -> None:
    # gold={a, b}, retrieved=[a, x, b]: a at rank 1, b at rank 3.
    # recall@1 = 1/2 = 0.5, recall@2 = 1/2 = 0.5, recall@3 = 2/2 = 1.
    # first hit is a at rank 1 -> RR = 1/1 = 1.
    retrieved = ["a", "x", "b"]
    gold = ["a", "b"]
    assert recall_at_k(retrieved, gold, 1) == 0.5
    assert recall_at_k(retrieved, gold, 2) == 0.5
    assert recall_at_k(retrieved, gold, 3) == 1.0
    assert first_hit_rank(retrieved, gold, 10) == 1
    assert reciprocal_rank(retrieved, gold, 10) == 1.0


def test_empty_results_score_zero() -> None:
    # retrieved=[], gold={a}: nothing found.
    # recall@5 = 0/1 = 0, first hit rank = None, RR = 0.
    assert recall_at_k([], ["a"], 5) == 0.0
    assert first_hit_rank([], ["a"], 10) is None
    assert reciprocal_rank([], ["a"], 10) == 0.0


def test_empty_gold_is_invalid() -> None:
    # A case with no gold topics has no right answer: every metric refuses it.
    with pytest.raises(ValueError):
        recall_at_k(["a"], [], 5)
    with pytest.raises(ValueError):
        first_hit_rank(["a"], [], 10)
    with pytest.raises(ValueError):
        reciprocal_rank(["a"], [], 10)


def test_k_below_one_is_invalid() -> None:
    with pytest.raises(ValueError):
        recall_at_k(["a"], ["a"], 0)
    with pytest.raises(ValueError):
        first_hit_rank(["a"], ["a"], 0)


def test_gold_beyond_k_max_is_a_miss() -> None:
    # gold={g}, retrieved has g at rank 4, k_max=3: the top 3 are [x, y, z], no g.
    # first hit rank = None, RR = 0, recall@3 = 0/1 = 0.
    # With k_max=4 the same list gives rank 4, RR = 1/4 = 0.25.
    retrieved = ["x", "y", "z", "g"]
    gold = ["g"]
    assert first_hit_rank(retrieved, gold, 3) is None
    assert reciprocal_rank(retrieved, gold, 3) == 0.0
    assert recall_at_k(retrieved, gold, 3) == 0.0
    assert first_hit_rank(retrieved, gold, 4) == 4
    assert reciprocal_rank(retrieved, gold, 4) == 0.25


def test_k_larger_than_list_uses_whole_list() -> None:
    # retrieved=[x, a] (only 2 items), gold={a}, k=10: top-10 is just [x, a].
    # recall@10 = 1/1 = 1, first hit rank = 2, RR = 1/2.
    assert recall_at_k(["x", "a"], ["a"], 10) == 1.0
    assert first_hit_rank(["x", "a"], ["a"], 10) == 2
    assert reciprocal_rank(["x", "a"], ["a"], 10) == 0.5


def test_duplicates_count_once_at_first_position() -> None:
    # retrieved=[x, a, a, b], gold={a, b}.
    # Positions are kept as given: a at 2 (and again at 3, ignored), b at 4.
    # recall@3: top-3 = {x, a} -> 1/2 = 0.5 (the second a does not count twice).
    # recall@4: top-4 = {x, a, b} -> 2/2 = 1.
    # first hit rank = 2 (a's first position), RR = 1/2.
    retrieved = ["x", "a", "a", "b"]
    gold = ["a", "b"]
    assert recall_at_k(retrieved, gold, 3) == 0.5
    assert recall_at_k(retrieved, gold, 4) == 1.0
    assert first_hit_rank(retrieved, gold, 10) == 2
    assert reciprocal_rank(retrieved, gold, 10) == 0.5


def test_duplicate_retrieved_ids_never_push_recall_above_one() -> None:
    # retrieved=[a, a, a], gold={a}: recall@3 = |{a}| / 1 = 1, not 3.
    assert recall_at_k(["a", "a", "a"], ["a"], 3) == 1.0


def test_duplicate_gold_ids_count_once() -> None:
    # gold given as [a, a, b] means the set {a, b}; retrieved=[a]:
    # recall@1 = 1/2 = 0.5 (not 2/3).
    assert recall_at_k(["a"], ["a", "a", "b"], 1) == 0.5


def test_three_case_means() -> None:
    # case 1: gold={a}, retrieved=[a, x, y]  -> recall@1=1, recall@3=1, RR=1
    # case 2: gold={b}, retrieved=[x, b, y]  -> recall@1=0, recall@3=1, RR=1/2
    # case 3: gold={c, d}, retrieved=[x, y, z] -> recall@1=0, recall@3=0, RR=0
    # mean recall@1 = (1 + 0 + 0) / 3 = 1/3
    # mean recall@3 = (1 + 1 + 0) / 3 = 2/3
    # MRR = (1 + 0.5 + 0) / 3 = 0.5
    retrieved = [["a", "x", "y"], ["x", "b", "y"], ["x", "y", "z"]]
    gold = [["a"], ["b"], ["c", "d"]]
    assert mean_recall_at_k(retrieved, gold, 1) == pytest.approx(1 / 3)
    assert mean_recall_at_k(retrieved, gold, 3) == pytest.approx(2 / 3)
    assert mean_reciprocal_rank(retrieved, gold, 10) == pytest.approx(0.5)


def test_mean_of_nothing_is_invalid() -> None:
    with pytest.raises(ValueError):
        mean([])
    # mean([0.5, 1.0]) = 1.5 / 2 = 0.75
    assert mean([0.5, 1.0]) == 0.75


def test_mean_helpers_reject_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        mean_recall_at_k([["a"]], [["a"], ["b"]], 1)
    with pytest.raises(ValueError):
        mean_reciprocal_rank([["a"]], [["a"], ["b"]], 10)


def test_rank_results_breaks_score_ties_by_cre_id() -> None:
    # Scores: c=0.9, b=0.5, a=0.5, d=0.1. b and a tie at 0.5 -> a before b (cre_id asc).
    # Expected order: c (0.9), a (0.5), b (0.5), d (0.1).
    raw = [("b", 0.5), ("d", 0.1), ("c", 0.9), ("a", 0.5)]
    assert rank_results(raw) == [("c", 0.9), ("a", 0.5), ("b", 0.5), ("d", 0.1)]


def test_rank_results_is_independent_of_input_order() -> None:
    # The same pairs in any input order give the same output order.
    raw = [("b", 0.5), ("a", 0.5), ("c", 0.5)]
    assert (
        rank_results(raw)
        == rank_results(list(reversed(raw)))
        == [
            ("a", 0.5),
            ("b", 0.5),
            ("c", 0.5),
        ]
    )


def test_rank_results_removes_duplicates_keeping_best_score() -> None:
    # a appears with 0.2 and 0.8: after sorting, (a, 0.8) comes first and is kept.
    # Expected: a (0.8), b (0.5). The (a, 0.2) entry is dropped.
    raw = [("a", 0.2), ("b", 0.5), ("a", 0.8)]
    assert rank_results(raw) == [("a", 0.8), ("b", 0.5)]


def test_rank_results_of_nothing_is_empty() -> None:
    assert rank_results([]) == []


def test_ties_decide_the_rank_deterministically() -> None:
    # Topics a and g tie at 0.7; gold={g}. After rank_results: [a, g] (a < g).
    # So g is at rank 2 every run: recall@1 = 0, recall@2 = 1, RR = 1/2.
    ranked = rank_results([("g", 0.7), ("a", 0.7)])
    ids = [cre_id for cre_id, _ in ranked]
    assert ids == ["a", "g"]
    assert recall_at_k(ids, ["g"], 1) == 0.0
    assert recall_at_k(ids, ["g"], 2) == 1.0
    assert reciprocal_rank(ids, ["g"], 10) == 0.5
