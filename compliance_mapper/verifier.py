"""LLM verifier (week 2 step 4): judge the retriever's top K topics for one query.

The retriever ranks topics by similarity; an LLM can read the requirement and each topic
and say whether an expert would link them. This module holds only pure functions:
building the prompt, checking the answer, re-ordering, and the confidence threshold. The
network call lives in llm_client.py; tests use a fake call instead.

Rules (docs/EVAL-RULES.md section 6, docs/VERIFIER-PLAN.md):
- the candidates' text is the index text with the case's standard held out (no leakage);
- the LLM sees neutral labels "A".."J" and the topic text only, never a topic id: the
  code keeps the label -> id map and never sends it;
- standards' section/control ids ("AC-11", "WSTG-SESS-01", "C6", ...) are stripped from
  the query and the candidate texts by prompt_ids.strip_ids (prompt only; the index is
  unchanged), titles and statements kept word for word;
- every shown label must be judged exactly once, or the answer is malformed (a "verifier
  failure"): the case keeps the retriever order and is never auto-accepted;
- auto-accept: the #1 after verification has verdict "match" AND confidence >= threshold
  (a confident "no_match" or "related" is never auto-accepted).

Step 5 ("abstain", owner 2026-12-03) is prompt v4: the same prompt plus ONE instruction
(NONE_FIT_RULE), and the answer schema gains one required field, none_fit (true when no
candidate fits). The ranking is step 4's; auto-accept also needs none_fit false. v3 is
kept exactly as it was, so step 4's cached answers keep their cache keys.
"""

import hashlib
import json
import math
import string
from collections.abc import Sequence
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from compliance_mapper.prompt_ids import patterns_fingerprint, strip_ids

K = 10  # candidates judged per query: the retriever's top 10
LABELS = string.ascii_uppercase[:K]  # "ABCDEFGHIJ": one neutral letter per shown candidate
# v2: neutral labels instead of topic ids; v3: standards' section/control ids stripped.
PROMPT_VERSION = "v3"  # step 4; bump on any prompt/schema change
PROMPT_VERSION_ABSTAIN = "v4"  # step 5: v3 + NONE_FIT_RULE + the none_fit field
VERDICT_ORDER = {"match": 0, "related": 1, "no_match": 2}
THRESHOLD_GRID = (0.5, 0.6, 0.7, 0.8, 0.9)
PRECISION_TARGET = 0.70  # lower bound of the 95% CI must reach this (owner, 2026-11-30)
WILSON_Z = 1.96  # the normal quantile for a two-sided 95% interval

# The letters the answer schema allows, spelled out so the schema sent to the model lists
# them as an enum (the model cannot answer with an id or a made-up letter).
Label = Literal["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
if "".join(get_args(Label)) != LABELS:  # checked once, when the module is imported
    raise RuntimeError(f"Label must list exactly the letters {LABELS!r}, in order")

# The fixed wording of the prompt. prompt_template_sha() hashes all of it, so any edit here
# changes every cache key and forces new calls. {n}, {first}, {last}, {label} are filled in
# by build_prompt.
# The catalogue is not named: naming it would invite the model to recall its published
# mappings instead of reading the texts (owner, 2026-11-30).
PROMPT_INTRO = (
    "You check whether a security requirement matches topics from a catalogue of "
    "security topics that links the sections of many standards."
)
REQUIREMENT_HEADER = "Requirement:"
CANDIDATES_HEADER = (
    "{n} candidate topics, labelled {first} to {last} in the order a search engine ranked "
    "them (the order may be wrong). Each shows the topic's name on its first line, then "
    "text from other standards that experts linked to the topic:"
)
CANDIDATE_HEADER = "Candidate {label}:"
TEXT_OPEN = "<<<"
TEXT_CLOSE = ">>>"
ANSWER_RULES = (
    "For EVERY candidate, return exactly one judgement with:\n"
    '- label: the candidate\'s letter, copied exactly (for example "A");\n'
    '- verdict: "match" if the requirement is mainly about this topic (an expert would '
    'link the requirement to it), "related" if it overlaps the topic but is not mainly '
    'about it, "no_match" otherwise;\n'
    "- confidence: your probability, from 0 to 1, that an expert would link the "
    "requirement to this topic.\n"
    "Return each of the {n} labels ({first} to {last}) exactly once, and no other labels."
)
# Step 5's only prompt change (prompt v4), added after ANSWER_RULES.
NONE_FIT_RULE = (
    "Also return none_fit: true if none of the candidates fits the requirement (an expert "
    "would link the requirement to none of them), false if at least one does."
)


# WARNING: these two classes ARE part of the prompt. Their docstrings and Field
# descriptions are sent to the model inside the structured-output schema, so editing them
# changes prompt_template_sha() and every cache key, and forces 254 new calls.
class Judgement(BaseModel):
    """The LLM's judgement of one candidate topic, named by its letter (never its id)."""

    label: Label = Field(description='the candidate\'s letter, copied exactly (e.g. "A")')
    verdict: Literal["match", "related", "no_match"]
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="probability (0 to 1) that an expert would link the requirement to it",
    )


class Verification(BaseModel):
    """The LLM's answer for one query: one judgement per candidate."""

    judgements: list[Judgement]


class VerificationAbstain(BaseModel):
    """The LLM's answer for one query: one judgement per candidate, and whether none fits."""

    # Same schema title as v3, so the only schema difference is the none_fit field (and
    # this one-line description). WARNING: like Verification, this class IS prompt v4.
    model_config = ConfigDict(title="Verification")

    judgements: list[Judgement]
    none_fit: bool


# The answer schema of each prompt version.
SCHEMAS: dict[str, type[BaseModel]] = {
    PROMPT_VERSION: Verification,
    PROMPT_VERSION_ABSTAIN: VerificationAbstain,
}


def prompt_template_sha(version: str = PROMPT_VERSION) -> str:
    """sha256 of the fixed prompt wording, the prompt version, the answer schema and the
    id-stripping patterns.

    Part of every cache key: editing any wording constant above, the schema (which is
    sent to the model as the structured-output format) or an id pattern changes the key,
    so an old answer is never reused for a new prompt, even if PROMPT_VERSION was not
    bumped. For v3 the hashed payload is exactly what it was before v4 existed, so step
    4's cached answers keep their keys (a test pins the value).
    """
    wording = [
        PROMPT_INTRO,
        REQUIREMENT_HEADER,
        CANDIDATES_HEADER,
        CANDIDATE_HEADER,
        TEXT_OPEN,
        TEXT_CLOSE,
        ANSWER_RULES,
    ]
    if version == PROMPT_VERSION_ABSTAIN:
        wording.append(NONE_FIT_RULE)
    payload = json.dumps(
        {
            "prompt_version": version,
            "labels": LABELS,
            "wording": wording,
            "schema": SCHEMAS[version].model_json_schema(),
            "id_patterns": patterns_fingerprint(),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def shown_labels(n: int) -> list[str]:
    """The letters for n shown candidates: "A", "B", ... in the retriever's order."""
    if not 1 <= n <= len(LABELS):
        raise ValueError(f"can label 1 to {len(LABELS)} candidates, got {n}")
    return list(LABELS[:n])


def label_map(shown_ids: Sequence[str]) -> dict[str, str]:
    """label -> cre_id for the shown candidates, in retriever order.

    Only the code keeps this map; it is never sent to the LLM, which sees letters only.
    """
    return dict(zip(shown_labels(len(shown_ids)), shown_ids, strict=True))


def build_prompt(query: str, texts: Sequence[str], version: str = PROMPT_VERSION) -> str:
    """The full prompt for one query: task, requirement, lettered candidates, answer rules.

    texts are the candidates' index texts in the retriever's order (topic name on the
    first line, then the linked texts, the case's standard held out). The query and every
    text go through strip_ids, so standards' section/control ids never reach the model;
    everything else is shown unchanged. This function never receives a topic id, so it
    cannot put one in the prompt. Text is fenced with <<< >>> so it reads as data.
    version "v4" (step 5) adds NONE_FIT_RULE after the answer rules; nothing else changes.
    """
    labels = shown_labels(len(texts))
    fill = {"n": len(texts), "first": labels[0], "last": labels[-1]}
    lines = [
        PROMPT_INTRO,
        "",
        REQUIREMENT_HEADER,
        TEXT_OPEN,
        strip_ids(query)[0].strip(),
        TEXT_CLOSE,
        "",
        CANDIDATES_HEADER.format(**fill),
        "",
    ]
    for label, text in zip(labels, texts, strict=True):
        shown = strip_ids(text)[0]
        lines += [CANDIDATE_HEADER.format(label=label), TEXT_OPEN, shown, TEXT_CLOSE, ""]
    lines.append(ANSWER_RULES.format(**fill))
    if version == PROMPT_VERSION_ABSTAIN:
        lines.append(NONE_FIT_RULE)
    return "\n".join(lines)


def check_judgements(parsed: dict[str, Any] | None, labels: Sequence[str]) -> str | None:
    """Why an answer is malformed, or None if it judges every shown label exactly once.

    Pydantic already checked the types, the verdict values, that each label is one of
    "A".."J" and the 0-1 confidence range. This adds what the schema cannot say: when
    fewer than 10 candidates are shown, only their letters count, each exactly once.
    """
    if parsed is None:
        return "no parsed answer"
    got = [j["label"] for j in parsed["judgements"]]
    if len(got) != len(set(got)):
        return "a label is judged twice"
    if set(got) != set(labels):
        missing = sorted(set(labels) - set(got))
        extra = sorted(set(got) - set(labels))
        return f"labels do not match the candidates (missing {missing}, extra {extra})"
    return None


def with_cre_ids(
    judgements: Sequence[dict[str, Any]], labels: dict[str, str]
) -> list[dict[str, Any]]:
    """Each judgement plus the cre_id its letter stands for (only after check_judgements).

    The LLM answers with letters; the label -> cre_id map turns them back into topics.
    """
    return [{**j, "cre_id": labels[j["label"]]} for j in judgements]


def order_by_verdict(
    retriever_ids: Sequence[str], judgements: Sequence[dict[str, Any]]
) -> list[str]:
    """Re-order the judged candidates; keep every other candidate after them, in order.

    judgements carry a cre_id (see with_cre_ids). Sort key: verdict (match, related,
    no_match); inside the "match" group, confidence (highest first); then the retriever's
    rank. So related and no_match candidates keep the retriever's order.

    Seventh amendment (owner, 2026-12-02, before the full run): confidence used to order
    every group. The scored model (Groq openai/gpt-oss-120b) reads confidence as how sure
    it is of its own verdict ("no_match, 0.95" = surely not a match), not as the declared
    "probability that an expert would link it", so sorting no_match by confidence would
    put the surest misses first. For "match" both readings agree.
    """
    by_id = {j["cre_id"]: j for j in judgements}
    rank = {cre_id: i for i, cre_id in enumerate(retriever_ids)}

    def key(cre_id: str) -> tuple[int, float, int]:
        """(verdict group, minus confidence for a match else 0, retriever rank)."""
        judgement = by_id[cre_id]
        is_match = judgement["verdict"] == "match"
        confidence = -float(judgement["confidence"]) if is_match else 0.0
        return VERDICT_ORDER[judgement["verdict"]], confidence, rank[cre_id]

    judged = sorted((c for c in retriever_ids if c in by_id), key=key)
    return judged + [c for c in retriever_ids if c not in by_id]


def top_judgement(order: Sequence[str], judgements: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The judgement of the topic ranked #1 after verification."""
    by_id = {j["cre_id"]: j for j in judgements}
    return by_id[order[0]]


def is_accepted(top: dict[str, Any] | None, threshold: float) -> bool:
    """Auto-accept: the #1's verdict is "match" AND its confidence >= threshold.

    A confident "no_match" or "related" must never be auto-accepted (owner's correction,
    2026-11-30, before any call). top is None for a malformed answer: never accepted.
    """
    return top is not None and top["verdict"] == "match" and top["confidence"] >= threshold


def is_auto_accepted(top: dict[str, Any] | None, none_fit: bool | None, threshold: float) -> bool:
    """Step 5's auto-accept: none_fit is not true AND the step-4 rule (is_accepted) holds.

    none_fit true means the model says no candidate fits: always human review. For a
    step-4 answer none_fit is None (no such field), so this is exactly is_accepted.
    """
    return none_fit is not True and is_accepted(top, threshold)


def wilson_interval(successes: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """The Wilson score interval (95% with z = 1.96) for a proportion successes / n.

    With p = successes / n:
        centre = (p + z^2 / (2n)) / (1 + z^2 / n)
        half   = z / (1 + z^2 / n) * sqrt(p (1 - p) / n + z^2 / (4 n^2))
        interval = [centre - half, centre + half]

    Why not the bootstrap used for recall: when a few accepted cases are all correct,
    every resample is all correct, so the percentile bootstrap says [1.0, 1.0] (3 of 3
    accepted would "prove" precision >= 0.70). Wilson's interval stays honest for small n
    and for p = 0 or 1: 3/3 gives a lower bound of 0.44, 10/10 gives 0.72. The clamp to
    [0, 1] only removes float rounding (0 successes gives -3e-17 instead of 0).
    """
    if n < 1:
        raise ValueError(f"a proportion needs at least one case, got n={n}")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be between 0 and n={n}, got {successes}")
    p = successes / n
    z2 = z * z
    denominator = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denominator
    half = z / denominator * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


def choose_threshold(rows: Sequence[dict[str, Any]], target: float) -> float | None:
    """The LOWEST threshold whose precision CI lower bound reaches the target, else None.

    rows come from the grid in increasing threshold order, each with its precision's
    95% Wilson interval (wilson_interval); a row with nothing accepted has no precision
    and can never be chosen. The target is never lowered.
    """
    for row in rows:
        if row["precision_ci"] is not None and row["precision_ci"][0] >= target:
            threshold: float = row["threshold"]
            return threshold
    return None
