"""LLM verifier (week 2 step 4): judge the retriever's top K topics for one query.

The retriever ranks topics by similarity; an LLM can read the requirement and each topic
and say whether an expert would link them. This module holds only pure functions:
building the prompt, checking the answer, re-ordering, and the confidence threshold. The
network call lives in llm_client.py; tests use a fake call instead.

Rules (docs/EVAL-RULES.md section 6, docs/VERIFIER-PLAN.md):
- the candidates' text is the index text with the case's standard held out (no leakage);
- every candidate must be judged exactly once, or the case is a "verifier failure" and
  keeps the retriever order (never silently dropped);
- auto-accept: the #1 after verification has verdict "match" and confidence >= threshold.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

K = 10  # candidates judged per query: the retriever's top 10
PROMPT_VERSION = "v1"  # change this whenever the prompt or schema text changes
VERDICT_ORDER = {"match": 0, "related": 1, "no_match": 2}
THRESHOLD_GRID = (0.5, 0.6, 0.7, 0.8, 0.9)
PRECISION_TARGET = 0.70  # lower bound of the 95% CI must reach this (owner, 2026-11-30)


class Judgement(BaseModel):
    """The LLM's judgement of one candidate topic."""

    cre_id: str = Field(description="the candidate's id, copied exactly")
    verdict: Literal["match", "related", "no_match"]
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="probability (0 to 1) that an expert would link the requirement to it",
    )


class Verification(BaseModel):
    """The LLM's answer for one query: one judgement per candidate."""

    judgements: list[Judgement]


@dataclass(frozen=True)
class Candidate:
    """One topic shown to the LLM: id, name and the linked text of OTHER standards."""

    cre_id: str
    name: str
    linked_text: str


def candidate_from_index_text(cre_id: str, index_text: str) -> Candidate:
    """Split a topic's index text (name on the first line, then linked texts) in two.

    The index text is built by topic_text.build_topic_text with the case's standard held
    out, so nothing from the held-out standard reaches the LLM through a candidate.
    """
    name, _, rest = index_text.partition("\n")
    return Candidate(cre_id, name.strip(), rest.strip())


def build_prompt(query: str, candidates: Sequence[Candidate]) -> str:
    """The full prompt for one query: task, requirement, numbered candidates, answer rules.

    Candidates are shown in the retriever's order, and the prompt says that order may be
    wrong. Text is fenced with <<< >>> so it reads as data, not instructions.
    """
    lines = [
        "You check whether a security requirement maps to topics of OWASP OpenCRE, a "
        "catalogue of security topics that links the sections of many standards.",
        "",
        "Requirement:",
        "<<<",
        query.strip(),
        ">>>",
        "",
        f"{len(candidates)} candidate topics, in the order a search engine ranked them (the "
        "order may be wrong). Each has an id, a name, and text from other standards that "
        "experts linked to the topic:",
        "",
    ]
    for i, c in enumerate(candidates, start=1):
        lines += [
            f"[{i}] id: {c.cre_id}",
            f"name: {c.name}",
            "linked text:",
            "<<<",
            c.linked_text or "(none)",
            ">>>",
            "",
        ]
    lines += [
        "For EVERY candidate, return exactly one judgement with:",
        "- cre_id: the candidate's id, copied exactly;",
        '- verdict: "match" if the requirement is mainly about this topic (an expert would '
        'link the requirement to it), "related" if it overlaps the topic but is not mainly '
        'about it, "no_match" otherwise;',
        "- confidence: your probability, from 0 to 1, that an expert would link the "
        "requirement to this topic.",
        f"Return each of the {len(candidates)} ids exactly once, and no other ids.",
    ]
    return "\n".join(lines)


def check_judgements(parsed: dict[str, Any] | None, candidate_ids: Sequence[str]) -> str | None:
    """Why an answer is unusable, or None if it judges every candidate exactly once.

    Pydantic already checked the types, verdict values and the 0-1 confidence range.
    """
    if parsed is None:
        return "no parsed answer"
    ids = [j["cre_id"] for j in parsed["judgements"]]
    if len(ids) != len(set(ids)):
        return "an id is judged twice"
    if set(ids) != set(candidate_ids):
        missing = sorted(set(candidate_ids) - set(ids))
        extra = sorted(set(ids) - set(candidate_ids))
        return f"ids do not match the candidates (missing {missing}, extra {extra})"
    return None


def order_by_verdict(
    retriever_ids: Sequence[str], judgements: Sequence[dict[str, Any]]
) -> list[str]:
    """Re-order the judged candidates; keep every other candidate after them, in order.

    Sort key: verdict (match, related, no_match), then confidence (highest first), then
    the retriever's rank (so ties keep the retriever's order).
    """
    by_id = {j["cre_id"]: j for j in judgements}
    rank = {cre_id: i for i, cre_id in enumerate(retriever_ids)}
    judged = [c for c in retriever_ids if c in by_id]
    judged.sort(
        key=lambda c: (VERDICT_ORDER[by_id[c]["verdict"]], -by_id[c]["confidence"], rank[c])
    )
    return judged + [c for c in retriever_ids if c not in by_id]


def top_judgement(order: Sequence[str], judgements: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The judgement of the topic ranked #1 after verification."""
    by_id = {j["cre_id"]: j for j in judgements}
    return by_id[order[0]]


def is_accepted(top: dict[str, Any] | None, threshold: float) -> bool:
    """Auto-accept: the #1 is a "match" with confidence >= threshold. Failures never are."""
    return top is not None and top["verdict"] == "match" and top["confidence"] >= threshold


def choose_threshold(rows: Sequence[dict[str, Any]], target: float) -> float | None:
    """The LOWEST threshold whose precision CI lower bound reaches the target, else None.

    rows come from the grid in increasing threshold order; a row with nothing accepted
    has no precision and can never be chosen. The target is never lowered.
    """
    for row in rows:
        if row["precision_ci"] is not None and row["precision_ci"][0] >= target:
            threshold: float = row["threshold"]
            return threshold
    return None
