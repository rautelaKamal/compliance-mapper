"""Shared data shapes of the live service (week 3), in one place.

The workflow (compliance_mapper/workflow.py), the HTTP API (compliance_mapper/api.py) and
the MCP server (compliance_mapper/mcp_server.py) all speak these types, so each can be
built and tested on its own with fakes. The contract is described in docs/CONTRACTS.md
section 7.

One mapping, in plain words:
1. retrieve: the adopted retriever (step 1b) proposes the top 10 topics (Candidate, in
   retriever order, no verdict yet);
2. verify: the LLM verifier (step 5's prompt v4, the verifier of the adopted step 6b)
   judges them; the candidates come back in the final order with a verdict and a
   confidence each, plus none_fit: whether the verifier says no candidate fits
   (VerifierResult);
3. the proposal (MappingProposal) waits for a human (PendingReview), unless it is
   auto-accepted. Auto-accept needs a threshold, and no scored step found one
   (config.LIVE_AUTO_ACCEPT_THRESHOLD is None), so every mapping is reviewed;
4. the reviewer accepts, rejects or corrects it (ReviewDecision) and the decision is
   saved (SavedDecision).
"""

from collections.abc import Callable
from datetime import datetime
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, Field, StringConstraints, model_validator

Verdict = Literal["match", "related", "no_match"]
ReviewAction = Literal["accept", "reject", "correct"]

# Longest query accepted, in characters (after stripping spaces at both ends), by the HTTP
# API and the MCP server alike. A security rule is a sentence or a short paragraph, so this
# leaves plenty of room. It bounds the work one request can cause: the whole query goes
# into the LLM verifier's prompt, which costs tokens on a free tier, while the embedder
# reads only its first max_seq_length tokens (embedding.py), so a longer text would not
# even help retrieval.
MAX_QUERY_CHARS = 4000
# What none_fit means, shared by VerifierResult and MappingProposal (and shown in the API
# schema). Its default None also covers proposals saved before the field existed (owner,
# 2026-12-09: the live service switched to step 6b, whose prompt v4 asks for none_fit).
NONE_FIT_DESCRIPTION = (
    "true: the LLM verifier says none of the candidates fits the rule; false: at least one "
    "does; null: no verifier answer, or a proposal made before this field existed"
)
# Which configuration made a proposal (owner, 2026-12-09: the live service can run the
# fine-tuned or the base embedding model, LIVE_EMBEDDING in .env). The workflow sets both
# on every new proposal; None only on a proposal saved before these fields existed
# (migrations/003_mapping_provenance.sql), made by the live service before step 6b went
# live (base BAAI/bge-m3, prompt v3).
EMBEDDING_MODEL_DESCRIPTION = (
    "the embedding model whose live index found the candidates: 'step6-seed1' (step 6b's "
    "fine-tuned bge-m3, seed 1) or 'BAAI/bge-m3' (the base model); null: a proposal made "
    "before this field existed, i.e. before step 6b went live"
)
PROMPT_VERSION_DESCRIPTION = (
    "the version of the prompt the LLM verifier was asked with ('v4': step 5's prompt, "
    "which also asks for none_fit); null: a proposal made before this field existed, i.e. "
    "before step 6b went live"
)
# A reviewer's name: spaces at both ends removed, then at least one character.
ReviewerName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Candidate(BaseModel):
    """One topic proposed for a query."""

    cre_id: str
    name: str
    retriever_rank: int = Field(ge=1, description="1 = the retriever's best")
    verdict: Verdict | None = Field(
        default=None, description="None: not judged (retrieval only, or no usable answer)"
    )
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class VerifierResult(BaseModel):
    """What the verify step returns: the candidates in their final order, and who judged.

    verifier is "<provider>/<model>" of the LLM that answered, or None when no LLM gave a
    usable answer; then the candidates keep the retriever's order without verdicts,
    verifier_error says why and none_fit is None.
    """

    candidates: list[Candidate]
    verifier: str | None
    verifier_error: str | None
    none_fit: bool | None = Field(default=None, description=NONE_FIT_DESCRIPTION)


class MappingProposal(BaseModel):
    """What the system proposes for one query, before any human decision."""

    query: str
    candidates: list[Candidate] = Field(description="final order: the verifier's, if any")
    verifier: str | None
    verifier_error: str | None
    none_fit: bool | None = Field(default=None, description=NONE_FIT_DESCRIPTION)
    auto_accept_threshold: float | None = Field(description="None: never auto-accept")
    auto_accepted: bool
    embedding_model: str | None = Field(default=None, description=EMBEDDING_MODEL_DESCRIPTION)
    prompt_version: str | None = Field(default=None, description=PROMPT_VERSION_DESCRIPTION)


class ReviewDecision(BaseModel):
    """A reviewer's decision on one proposal.

    - accept: the reviewer confirms cre_ids, which must be among the proposal's
      candidates (checked by the workflow, which knows the proposal);
    - reject: none of the candidates fits and the reviewer names no topic;
    - correct: the reviewer names the right topic(s) themselves; any existing topic id
      (checked by the workflow).
    """

    action: ReviewAction
    cre_ids: list[str] = Field(default_factory=list)
    reviewer: ReviewerName
    note: str | None = None

    @model_validator(mode="after")
    def check_cre_ids(self) -> "ReviewDecision":
        """reject has no topics; accept and correct have at least one; no duplicates."""
        if self.action == "reject" and self.cre_ids:
            raise ValueError("reject takes no cre_ids")
        if self.action != "reject" and not self.cre_ids:
            raise ValueError(f"{self.action} needs at least one cre_id")
        if len(set(self.cre_ids)) != len(self.cre_ids):
            raise ValueError("cre_ids has duplicates")
        return self


class PendingReview(BaseModel):
    """A proposal waiting for a human, identified by its workflow thread id."""

    thread_id: str
    proposal: MappingProposal
    created_at: datetime


class SavedDecision(BaseModel):
    """The final decision on one query, as stored.

    action "auto_accept" (reviewer "auto") is only possible once a threshold is set.
    """

    thread_id: str
    query: str
    action: ReviewAction | Literal["auto_accept"]
    cre_ids: list[str]
    reviewer: str
    note: str | None
    proposal: MappingProposal
    decided_at: datetime


class LinkedSection(BaseModel):
    """A section of a standard that experts linked to a topic ("Linked To" links only).

    section_text is what the service may show (restricted.shown_text): the full text for
    allow-listed standards, the title for ISO 27001 / CCM / ETSI, else the marker
    "[text omitted: licence]".
    """

    standard_name: str
    section_id: str
    section_text: str = Field(
        description=(
            "full text for allow-listed standards; the title for ISO 27001, Cloud Controls "
            "Matrix and ETSI; '[text omitted: licence]' for any other standard"
        )
    )
    hyperlink: str | None


class TopicDetail(BaseModel):
    """One OpenCRE topic and the sections of standards experts linked to it."""

    cre_id: str
    name: str
    parent_cre_ids: list[str]
    linked_sections: list[LinkedSection] = Field(description="sorted by standard, section")


class UnknownThreadError(KeyError):
    """No mapping with this thread id."""


class AlreadyDecidedError(ValueError):
    """The mapping was already decided (reviewed or auto-accepted)."""


class InvalidDecisionError(ValueError):
    """The decision does not fit the proposal (e.g. accepts a topic that was not proposed)."""


RetrieveFn = Callable[[str], list[Candidate]]
VerifyFn = Callable[[str, list[Candidate]], VerifierResult]
TopicLookup = Callable[[str], TopicDetail | None]


class MappingWorkflow(Protocol):
    """What the API and the MCP server call. compliance_mapper.workflow implements it."""

    def start(self, query: str) -> PendingReview | SavedDecision:
        """Retrieve and verify; return the pending review (or the decision, if auto-accepted)."""
        ...

    def pending(self) -> list[PendingReview]:
        """Every mapping still waiting for a human, oldest first."""
        ...

    def review(self, thread_id: str, decision: ReviewDecision) -> SavedDecision:
        """Apply a human decision and save it.

        Raises UnknownThreadError, AlreadyDecidedError or InvalidDecisionError.
        """
        ...
