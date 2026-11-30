"""Tests for the reranker's truncation rule and re-ordering (no model needed)."""

import pytest

from compliance_mapper.memory import parse_swapusage, parse_vm_stat
from compliance_mapper.rerank import cut_pair, rerank_order, reranker_ranking, topic_budget
from compliance_mapper.rrf import rrf_fuse


def test_short_pair_is_not_cut() -> None:
    q, t, cut = cut_pair([1, 2, 3], [4, 5], n_special=4, max_length=512, query_max=256)
    assert (q, t) == ([1, 2, 3], [4, 5])
    assert not cut.query_cut and not cut.topic_cut


def test_topic_gets_what_is_left_after_query_and_specials() -> None:
    # max 20, 4 special tokens, query 6 tokens -> topic budget 20 - 4 - 6 = 10.
    q, t, cut = cut_pair(list(range(6)), list(range(100, 130)), 4, max_length=20, query_max=8)
    assert len(q) == 6 and t == list(range(100, 110))  # the topic keeps its beginning
    assert cut.topic_cut and not cut.query_cut
    assert len(q) + len(t) + 4 == 20


def test_long_query_is_cut_first_then_topic() -> None:
    # query 30 > query_max 8 -> 8 kept; topic budget 20 - 4 - 8 = 8.
    q, t, cut = cut_pair(list(range(30)), list(range(50)), 4, max_length=20, query_max=8)
    assert q == list(range(8)) and len(t) == 8
    assert cut.query_cut and cut.topic_cut and cut.query_tokens == 30


def test_no_room_for_topic_raises() -> None:
    with pytest.raises(ValueError):
        topic_budget(query_kept=16, n_special=4, max_length=20)


def test_rerank_reorders_only_the_top_n_and_keeps_the_rest() -> None:
    candidates = [("a", 0.9), ("b", 0.8), ("c", 0.7), ("d", 0.6)]
    # Reranker prefers c over a over b; d is beyond top_n=3 and keeps its place.
    ranked = rerank_order(candidates, [1.0, 0.5, 2.0], top_n=3)
    assert ranked == [("c", 2.0), ("a", 1.0), ("b", 0.5), ("d", 0.6)]


def test_rerank_ties_break_by_cre_id() -> None:
    assert [c for c, _ in rerank_order([("z", 1.0), ("y", 0.5)], [0.3, 0.3], 2)] == ["y", "z"]


def test_memory_parsers_on_real_output_shapes() -> None:
    assert parse_swapusage("total = 14336.00M  used = 13710.25M  free = 625.75M  (encrypted)") == (
        13710.25
    )
    vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 3072.\n"
    vm += "Pages active: 10.\nPages inactive: 64.\n"
    assert parse_vm_stat(vm) == {"free": 48.0, "inactive": 1.0}


def test_reranker_ranking_orders_by_score_then_id() -> None:
    assert reranker_ranking([("b", 0.2), ("a", 0.9), ("c", 0.2)]) == ["a", "b", "c"]


def test_rrf_of_retriever_and_reranker_ranks_hand_worked() -> None:
    # retriever [a, b, c]; reranker scores make it [c, a, b]. k = 60:
    # a = 1/61 + 1/62 = 0.032522; b = 1/62 + 1/63 = 0.032002; c = 1/63 + 1/61 = 0.032266
    # -> fused order a, c, b: the reranker lifts c above b but not above a.
    fused = rrf_fuse([["a", "b", "c"], reranker_ranking([("a", 1.0), ("b", 0.5), ("c", 2.0)])], 3)
    assert [cre_id for cre_id, _ in fused] == ["a", "c", "b"]
