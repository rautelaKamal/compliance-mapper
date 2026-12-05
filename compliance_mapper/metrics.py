"""Retrieval metrics, written by hand so every line can be explained (docs/CONTRACTS.md s.6).

Vocabulary:
- retrieved_ids: the topic ids a search returned, best first (rank 1 = first item).
- gold_ids: the topic ids experts linked the section to (the answer key).

Edge-case rules, decided once here so every caller behaves the same:
- Empty gold -> ValueError. A case without an answer key is not a valid case; scoring it
  as 0 or 1 would silently distort the mean.
- Empty retrieved list -> recall 0, first-hit rank None, reciprocal rank 0.
- k (or k_max) larger than the retrieved list -> we simply use the whole list.
- k (or k_max) below 1 -> ValueError, "top-0" is a caller bug.
- Duplicate ids in retrieved -> counted once, at their FIRST position. Ranks are the
  positions in the list exactly as given (later copies are not removed, they just never
  count again), so a duplicate can never raise a score. Duplicate gold ids count once.
"""

from collections.abc import Mapping, Sequence


def check_k(k: int) -> None:
    """Raise ValueError if k is below 1, because a top-0 list cannot be scored."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")


def gold_set(gold_ids: Sequence[str]) -> set[str]:
    """Return the gold ids as a set, raising ValueError if there are none.

    A case with no gold topics has no right answer, so it must never reach the metrics.
    """
    gold = set(gold_ids)
    if not gold:
        raise ValueError("gold_ids is empty: a case without gold topics is invalid")
    return gold


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int) -> float:
    """Return the share of gold topics found in the first k retrieved ids.

    recall@k = |gold ∩ top-k| / |gold|. Taking set() of the top k means a duplicated id
    is only counted once.
    """
    check_k(k)
    gold = gold_set(gold_ids)
    top_k = set(retrieved_ids[:k])
    return len(gold & top_k) / len(gold)


def direct_neighbours(parents: Mapping[str, Sequence[str]]) -> dict[str, set[str]]:
    """Return {cre_id: its DIRECT parents and DIRECT children} from a {cre_id: parents} map.

    OpenCRE's topic tree is stored child -> parents (Topic.parent_cre_ids), so a topic's
    children are the topics that list it as a parent. Only one step up or down counts:
    grandparents, grandchildren and siblings are not neighbours. A topic listed as its own
    parent is ignored. Used by hierarchy_recall_at_k (a secondary metric, step 6).
    """
    neighbours: dict[str, set[str]] = {cre_id: set() for cre_id in parents}
    for child, child_parents in parents.items():
        for parent in child_parents:
            if parent == child:
                continue
            neighbours.setdefault(child, set()).add(parent)
            neighbours.setdefault(parent, set()).add(child)
    return neighbours


def hierarchy_recall_at_k(
    retrieved_ids: Sequence[str],
    gold_ids: Sequence[str],
    k: int,
    neighbours: Mapping[str, set[str]],
) -> float:
    """Return the share of gold topics found in the top k, where a direct neighbour also counts.

    SECONDARY metric (owner, 2026-12-05), never the headline: a gold topic counts as found
    if it, or one of its direct parents or children (neighbours, from direct_neighbours),
    is in the first k retrieved ids. Per case = found gold / all gold, like recall_at_k.
    Why: a direct parent or child of a gold topic is close in meaning, so this shows how
    many misses land one step away in the tree. One retrieved topic can count for several
    gold topics (e.g. the parent of two of them).
    It is never lower than recall_at_k for the same inputs.
    """
    check_k(k)
    gold = gold_set(gold_ids)
    top_k = set(retrieved_ids[:k])
    found = [g for g in gold if g in top_k or neighbours.get(g, set()) & top_k]
    return len(found) / len(gold)


def first_hit_rank(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k_max: int) -> int | None:
    """Return the 1-based rank of the first gold topic in the top k_max, or None if absent.

    We walk the list from the top, so a duplicated id is met at its first position.
    """
    check_k(k_max)
    gold = gold_set(gold_ids)
    for index, cre_id in enumerate(retrieved_ids[:k_max]):
        if cre_id in gold:
            return index + 1
    return None


def reciprocal_rank(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k_max: int) -> float:
    """Return 1 / (rank of the first gold topic), or 0.0 if no gold topic is in the top k_max.

    Rank 1 gives 1.0, rank 2 gives 0.5, rank 3 gives 0.333..., a miss gives 0.
    """
    rank = first_hit_rank(retrieved_ids, gold_ids, k_max)
    if rank is None:
        return 0.0
    return 1.0 / rank


def mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean, raising ValueError for an empty list.

    An average over zero cases is undefined; reporting 0.0 would look like a real score.
    """
    if not values:
        raise ValueError("cannot take the mean of zero values")
    return sum(values) / len(values)


def mean_recall_at_k(
    retrieved_per_case: Sequence[Sequence[str]], gold_per_case: Sequence[Sequence[str]], k: int
) -> float:
    """Return recall@k averaged over cases (case i = retrieved_per_case[i], gold_per_case[i]).

    zip(strict=True) raises ValueError if the two lists have different lengths.
    """
    values = [
        recall_at_k(retrieved, gold, k)
        for retrieved, gold in zip(retrieved_per_case, gold_per_case, strict=True)
    ]
    return mean(values)


def mean_reciprocal_rank(
    retrieved_per_case: Sequence[Sequence[str]],
    gold_per_case: Sequence[Sequence[str]],
    k_max: int,
) -> float:
    """Return MRR: the reciprocal rank (cut at k_max) averaged over cases.

    zip(strict=True) raises ValueError if the two lists have different lengths.
    """
    values = [
        reciprocal_rank(retrieved, gold, k_max)
        for retrieved, gold in zip(retrieved_per_case, gold_per_case, strict=True)
    ]
    return mean(values)


def rank_results(results: Sequence[tuple[str, float]]) -> list[tuple[str, float]]:
    """Return (cre_id, score) pairs sorted by score desc, then cre_id asc, without duplicates.

    Why: two topics with the same score could come back in any order from a database or a
    sort that is not stable across runs. Breaking ties by cre_id makes the order fixed, so
    the same inputs always give the same ranks. If a cre_id appears more than once, we keep
    its best-scoring entry (the first one after sorting) and drop the rest.
    """
    ordered = sorted(results, key=lambda pair: (-pair[1], pair[0]))
    seen: set[str] = set()
    unique: list[tuple[str, float]] = []
    for cre_id, score in ordered:
        if cre_id not in seen:
            seen.add(cre_id)
            unique.append((cre_id, score))
    return unique
