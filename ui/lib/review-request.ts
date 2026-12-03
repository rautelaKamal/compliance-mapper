// Builds the body of POST /review/{thread_id} from the review form, with the same rules as
// ReviewDecision in compliance_mapper/live_models.py: accept and correct need at least one
// topic id, reject has none, and the reviewer's name is required. Checking here gives the
// reviewer a quick message; the API checks again and stays the judge.

import type { ReviewAction, ReviewDecision } from "./api-types";

// What the review form holds when the reviewer presses "Save decision".
export type ReviewFormValues = {
  // null until the reviewer chooses; there is no default, so the choice is deliberate.
  action: ReviewAction | null;
  // accept: the ticked proposed topics, in the proposal's order.
  acceptIds: string[];
  // correct: the topic ids the reviewer added, each already checked with GET /topics/{id}.
  correctIds: string[];
  reviewer: string;
  note: string;
};

// The request body, or the reason the form cannot be sent yet.
export type BuildResult = { ok: true; decision: ReviewDecision } | { ok: false; problem: string };

/**
 * Check the form and build the ReviewDecision to send.
 *
 * The reviewer's name is sent without spaces at both ends (the API strips them too). A blank
 * note is sent as null. The topic ids come from the list that matches the chosen action, so
 * ticks left over from another action are never sent.
 */
export function buildReviewDecision(values: ReviewFormValues): BuildResult {
  const reviewer = values.reviewer.trim();
  if (reviewer === "") {
    return { ok: false, problem: "Enter the reviewer's name." };
  }
  if (values.action === null) {
    return { ok: false, problem: "Choose accept, reject or correct." };
  }
  const creIds = idsForAction(values.action, values);
  if (values.action === "accept" && creIds.length === 0) {
    return { ok: false, problem: "Tick at least one proposed topic to accept." };
  }
  if (values.action === "correct" && creIds.length === 0) {
    return { ok: false, problem: "Add at least one topic id and check it." };
  }
  const note = values.note.trim() === "" ? null : values.note;
  return { ok: true, decision: { action: values.action, cre_ids: creIds, reviewer, note } };
}

/** The topic ids that belong to an action: the ticked ones, the added ones, or none. */
function idsForAction(action: ReviewAction, values: ReviewFormValues): string[] {
  if (action === "accept") {
    return values.acceptIds;
  }
  if (action === "correct") {
    return values.correctIds;
  }
  return [];
}
