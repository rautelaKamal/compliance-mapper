"""Reciprocal Rank Fusion (RRF), written by hand.

RRF merges several ranked lists without looking at their scores, only at positions:
every list gives a topic 1 / (k + rank) points, and the points are added up. Why ranks
and not scores: a cosine similarity (0.2-0.8) and a ts_rank keyword score (0.0-0.1) are
on different scales, so adding them would let one search drown the other. Ranks are on
the same scale for every search.

k (default 60, from the original RRF paper) controls how much the top positions matter:
with a small k, rank 1 is worth far more than rank 10; with a large k they are closer.

Hand-worked example (k = 60): dense = [x, y], keywords = [y, z]
    x: 1/61            = 0.016393
    y: 1/62 + 1/61     = 0.032522   (in both lists -> wins)
    z: 1/62            = 0.016129
    fused order: y, x, z
"""

from collections.abc import Sequence

DEFAULT_RRF_K = 60


def rrf_scores(rankings: Sequence[Sequence[str]], k: int = DEFAULT_RRF_K) -> dict[str, float]:
    """Add up 1 / (k + rank) for every topic over every ranked list (rank starts at 1).

    If a topic appears twice in one list, only its first (best) position counts.
    """
    if k <= 0:
        raise ValueError(f"RRF k must be positive, got {k}")
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, cre_id in enumerate(ranking, start=1):
            if cre_id in seen:
                continue
            seen.add(cre_id)
            scores[cre_id] = scores.get(cre_id, 0.0) + 1.0 / (k + rank)
    return scores


def rrf_fuse(
    rankings: Sequence[Sequence[str]], top_n: int, k: int = DEFAULT_RRF_K
) -> list[tuple[str, float]]:
    """Return the top_n (cre_id, RRF score) pairs, best first; ties broken by cre_id."""
    scores = rrf_scores(rankings, k)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:top_n]
