// Made-up sample data in the API's shapes, like the examples in docs/API.md. The topics,
// names, ids and confidences are invented for tests; they are not real results.
import type {
  MappingProposal,
  PendingReview,
  SavedDecision,
  TopicDetail,
} from "../lib/api-types";

export const QUERY = "All admin logins need an OTP";

/** A proposal the (fake) LLM verifier judged: candidates in the verifier's order. */
export function judgedProposal(): MappingProposal {
  return {
    query: QUERY,
    candidates: [
      { cre_id: "111-111", name: "MFA", retriever_rank: 2, verdict: "match", confidence: 0.9 },
      {
        cre_id: "222-222",
        name: "Sessions",
        retriever_rank: 1,
        verdict: "related",
        confidence: 0.4,
      },
      {
        cre_id: "333-333",
        name: "Logging",
        retriever_rank: 3,
        verdict: "no_match",
        confidence: 0.05,
      },
    ],
    verifier: "fake/verifier",
    verifier_error: null,
    // The verifier found a fitting topic (MFA is a match).
    none_fit: false,
    auto_accept_threshold: null,
    auto_accepted: false,
    embedding_model: "step6-seed1",
    prompt_version: "v4",
  };
}

/** A proposal no LLM gave a usable answer for: search order, no verdicts, an error. */
export function unjudgedProposal(): MappingProposal {
  return {
    query: QUERY,
    candidates: [
      { cre_id: "222-222", name: "Sessions", retriever_rank: 1, verdict: null, confidence: null },
      { cre_id: "111-111", name: "MFA", retriever_rank: 2, verdict: null, confidence: null },
    ],
    verifier: null,
    verifier_error: "groq: RateLimitError (HTTP 429)",
    // No verifier answer, so no answer to "does none fit?" either.
    none_fit: null,
    auto_accept_threshold: null,
    auto_accepted: false,
    embedding_model: "step6-seed1",
    prompt_version: "v4",
  };
}

/** A judged proposal where the (fake) verifier says none of the candidates fits. */
export function noneFitProposal(): MappingProposal {
  return {
    ...judgedProposal(),
    candidates: [
      {
        cre_id: "222-222",
        name: "Sessions",
        retriever_rank: 1,
        verdict: "related",
        confidence: 0.3,
      },
      {
        cre_id: "333-333",
        name: "Logging",
        retriever_rank: 2,
        verdict: "no_match",
        confidence: 0.1,
      },
    ],
    none_fit: true,
  };
}

/** A mapping waiting for review. */
export function pendingReview(
  threadId = "thread-1",
  proposal: MappingProposal = judgedProposal(),
): PendingReview {
  return { thread_id: threadId, proposal, created_at: "2026-12-03T12:00:00Z" };
}

/** What the API answers after a decision was saved. */
export function savedDecision(overrides: Partial<SavedDecision> = {}): SavedDecision {
  return {
    thread_id: "thread-1",
    query: QUERY,
    action: "accept",
    cre_ids: ["111-111"],
    reviewer: "rev-1",
    note: null,
    proposal: judgedProposal(),
    decided_at: "2026-12-03T12:05:00Z",
    ...overrides,
  };
}

/** One topic with its linked sections. */
export function topicDetail(creId = "111-111", name = "Multi-factor authentication"): TopicDetail {
  return {
    cre_id: creId,
    name,
    parent_cre_ids: ["000-001"],
    linked_sections: [
      {
        standard_name: "ASVS",
        section_id: "V2.8.1",
        section_text: "Verify that time-based OTPs have a defined lifetime.",
        hyperlink: "https://example.org/asvs#v2.8.1",
      },
      {
        standard_name: "Example Standard",
        section_id: "EX-2",
        section_text: "A section without a web address.",
        hyperlink: null,
      },
    ],
  };
}
