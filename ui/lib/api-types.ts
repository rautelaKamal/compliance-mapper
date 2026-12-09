// The shapes the mapping API sends and accepts, written by hand from the Pydantic models in
// compliance_mapper/live_models.py and compliance_mapper/api.py (contract: docs/CONTRACTS.md
// section 7, docs/API.md). Field names are the API's, snake_case included. If those models
// change, change this file to match: it is the only place the UI describes the API.
//
// The UI trusts the API to send these shapes; it does not re-check them at run time.

// Longest rule the API accepts, in characters, after spaces at both ends are removed
// (MAX_QUERY_CHARS in live_models.py).
export const MAX_QUERY_CHARS = 4000;

// The LLM verifier's judgement of one candidate topic (Verdict).
export type Verdict = "match" | "related" | "no_match";

// What a reviewer can decide (ReviewAction).
export type ReviewAction = "accept" | "reject" | "correct";

// One topic proposed for a rule (Candidate).
export type Candidate = {
  cre_id: string;
  name: string;
  // 1 = the retriever's (search's) best.
  retriever_rank: number;
  // null: not judged (no usable verifier answer).
  verdict: Verdict | null;
  // 0..1, or null when not judged.
  confidence: number | null;
};

// What the system proposes for one rule, before any human decision (MappingProposal).
export type MappingProposal = {
  query: string;
  // Final order: the verifier's if it answered, otherwise the retriever's.
  candidates: Candidate[];
  // "<provider>/<model>" of the LLM that answered, or null when none gave a usable answer.
  verifier: string | null;
  // Why there are no verdicts, when verifier is null.
  verifier_error: string | null;
  // true: the verifier says none of the candidates fits the rule; false: at least one fits;
  // null: no verifier answer (verifier is null too), or a proposal saved before this field.
  none_fit: boolean | null;
  // null: never auto-accept (the setting today).
  auto_accept_threshold: number | null;
  auto_accepted: boolean;
  // Which configuration made the proposal: the embedding model whose live index found the
  // candidates ("step6-seed1": step 6b's fine-tuned bge-m3; "BAAI/bge-m3": the base model)
  // and the verifier's prompt version ("v4"). null: a proposal saved before these fields
  // existed, i.e. before step 6b went live.
  embedding_model: string | null;
  prompt_version: string | null;
};

// A proposal waiting for a human, identified by its workflow thread id (PendingReview).
export type PendingReview = {
  thread_id: string;
  proposal: MappingProposal;
  // ISO 8601 date-time.
  created_at: string;
};

// The body of POST /review/{thread_id} (ReviewDecision).
export type ReviewDecision = {
  action: ReviewAction;
  // accept: ids among the proposal's candidates; reject: empty; correct: any existing ids.
  cre_ids: string[];
  reviewer: string;
  note: string | null;
};

// The final decision on one rule, as stored (SavedDecision).
export type SavedDecision = {
  thread_id: string;
  query: string;
  // "auto_accept" is only possible once an auto-accept threshold is set.
  action: ReviewAction | "auto_accept";
  cre_ids: string[];
  reviewer: string;
  note: string | null;
  proposal: MappingProposal;
  // ISO 8601 date-time.
  decided_at: string;
};

// A section of another standard that experts linked to a topic (LinkedSection).
export type LinkedSection = {
  standard_name: string;
  section_id: string;
  section_text: string;
  hyperlink: string | null;
};

// One OpenCRE topic and the sections experts linked to it (TopicDetail).
export type TopicDetail = {
  cre_id: string;
  name: string;
  parent_cre_ids: string[];
  // Sorted by standard, then section.
  linked_sections: LinkedSection[];
};

// The answer of POST /map (MapPending or MapDecided in api.py). Today it is always
// "pending_review", because auto-accept is off.
export type MapResponse =
  | { status: "pending_review"; pending: PendingReview }
  | { status: "decided"; decision: SavedDecision };

// One item of a 422 validation error list (FastAPI's format). Only the fields the UI shows.
export type ValidationIssue = {
  loc: (string | number)[];
  msg: string;
};

// The "detail" of an error answer: a text, or FastAPI's list of validation issues.
export type ErrorDetail = string | ValidationIssue[];
