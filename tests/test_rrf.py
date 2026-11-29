"""Tests for hand-written Reciprocal Rank Fusion, on hand-worked examples."""

import pytest

from compliance_mapper.rrf import rrf_fuse, rrf_scores


def test_docstring_example() -> None:
    # k = 60, dense = [x, y], keywords = [y, z]:
    # x = 1/61 = 0.016393; y = 1/62 + 1/61 = 0.032522; z = 1/62 = 0.016129.
    fused = rrf_fuse([["x", "y"], ["y", "z"]], top_n=3, k=60)
    assert [cre_id for cre_id, _ in fused] == ["y", "x", "z"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1][1] == pytest.approx(1 / 61)


def test_ties_are_broken_by_cre_id() -> None:
    # a and b are both rank 1 in one list each -> equal scores -> alphabetical.
    assert [c for c, _ in rrf_fuse([["b"], ["a"]], top_n=2)] == ["a", "b"]


def test_small_k_rewards_the_top_more() -> None:
    # list1 = [p, q, r], list2 = [r]. k=1: p = 1/2, r = 1/4 + 1/2 = 0.75 -> r first.
    # k=100: p = 1/101 = 0.0099, r = 1/103 + 1/101 = 0.0196 -> r first too, but the
    # gap between rank 1 and rank 3 in list1 shrinks as k grows.
    small = rrf_scores([["p", "q", "r"], ["r"]], k=1)
    big = rrf_scores([["p", "q", "r"], ["r"]], k=100)
    assert small["p"] / small["q"] > big["p"] / big["q"]


def test_duplicates_in_one_list_count_once_and_top_n_cuts() -> None:
    scores = rrf_scores([["a", "a", "b"]], k=60)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 63)  # b keeps its position (3)
    assert rrf_fuse([["a", "b", "c"]], top_n=2) == rrf_fuse([["a", "b"]], top_n=2)


def test_empty_lists_and_bad_k() -> None:
    assert rrf_fuse([[], []], top_n=5) == []
    with pytest.raises(ValueError):
        rrf_scores([["a"]], k=0)
