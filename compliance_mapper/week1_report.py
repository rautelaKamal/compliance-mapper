"""Small pure helpers for the week-1 results report (scripts/make_week1_report.py).

They answer two questions about the eval misses, from data only:
- which misses were the most confidently wrong (the "worst misses" we read by hand), and
- how many misses landed next to the right answer in OpenCRE's topic tree (a parent,
  child or sibling of the gold topic), i.e. a granularity disagreement rather than a
  completely wrong topic.
"""

from collections.abc import Sequence
from typing import Any

from compliance_mapper.records import Topic

Parents = dict[str, list[str]]


def parent_map(topics: Sequence[Topic]) -> Parents:
    """Return {cre_id: [parent cre_ids]} so tree questions don't need the Topic objects."""
    return {t.cre_id: list(t.parent_cre_ids) for t in topics}


def ancestors(cre_id: str, parents: Parents) -> set[str]:
    """Return every topic above cre_id in the tree (parents, grandparents, ...).

    Walks upward with a simple to-do list; the `seen` set stops it if the data ever
    contained a cycle.
    """
    seen: set[str] = set()
    todo = list(parents.get(cre_id, []))
    while todo:
        current = todo.pop()
        if current not in seen:
            seen.add(current)
            todo.extend(parents.get(current, []))
    return seen


def tree_relation(candidate: str, gold: str, parents: Parents) -> str:
    """Describe where a retrieved topic sits relative to a gold topic in the CRE tree.

    Returns one of: "same", "below gold" (candidate is a descendant of gold), "above gold"
    (candidate is an ancestor of gold), "sibling" (they share a direct parent), "unrelated".
    """
    if candidate == gold:
        return "same"
    if gold in ancestors(candidate, parents):
        return "below gold"
    if candidate in ancestors(gold, parents):
        return "above gold"
    if set(parents.get(candidate, [])) & set(parents.get(gold, [])):
        return "sibling"
    return "unrelated"


def closest_relation(candidate: str, golds: Sequence[str], parents: Parents) -> str:
    """Return the closest relation of candidate to any of the gold topics.

    Order of closeness: same, below gold, above gold, sibling, unrelated.
    """
    order = ["same", "below gold", "above gold", "sibling", "unrelated"]
    found = [tree_relation(candidate, g, parents) for g in golds]
    return min(found, key=order.index) if found else "unrelated"


def misses(cases: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the result-file cases where no gold topic appeared in the retrieved top k."""
    return [c for c in cases if c["first_hit_rank"] is None]


def worst_misses(cases: Sequence[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Return the n most confidently wrong misses: highest top-1 score first.

    A miss with a high top-1 score is the system being sure and wrong, which is what a
    human review queue must catch, so these are the ones worth reading. Ties: case_id.
    """
    missed = [c for c in misses(cases) if c["retrieved"]]
    missed.sort(key=lambda c: (-c["retrieved"][0][1], c["case_id"]))
    return missed[:n]


def is_tree_near_miss(case: dict[str, Any], parents: Parents) -> bool:
    """True if a missed case retrieved, anywhere in its top k, a parent/child/sibling of gold."""
    near = {"below gold", "above gold", "sibling"}
    return any(
        closest_relation(cre_id, case["gold_cre_ids"], parents) in near
        for cre_id, _score in case["retrieved"]
    )


def count_tree_near_misses(cases: Sequence[dict[str, Any]], parents: Parents) -> int:
    """Count the misses that landed next to the gold topic in the tree (see is_tree_near_miss)."""
    return sum(1 for c in misses(cases) if is_tree_near_miss(c, parents))
