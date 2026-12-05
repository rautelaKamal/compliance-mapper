"use client";

import { useId, useState, type FormEvent } from "react";
import { submitReview, type ApiFailure } from "../lib/api-client";
import type { Candidate, PendingReview, ReviewAction, SavedDecision } from "../lib/api-types";
import { formatConfidence, verdictLabel } from "../lib/format";
import { buildReviewDecision } from "../lib/review-request";
import { ApiErrorMessage } from "./ApiErrorMessage";
import { TopicPicker, type CheckedTopic } from "./TopicPicker";

type Props = { pending: PendingReview; onDecided: (decision: SavedDecision) => void };

// The three choices, with a plain description of each (ReviewDecision in live_models.py).
const ACTIONS: { value: ReviewAction; label: string }[] = [
  { value: "accept", label: "Accept: one or more of the proposed topics are right" },
  { value: "reject", label: "Reject: none of the proposed topics fits" },
  { value: "correct", label: "Correct: name the right topic ids yourself" },
];

/**
 * The reviewer's decision on one pending mapping: name, accept / reject / correct, the topic
 * ids that go with it, and an optional note. It sends POST /review/{thread_id} and calls
 * onDecided with the saved decision; API errors (404, 409, 422, ...) are shown in the form.
 */
export function ReviewForm({ pending, onDecided }: Props) {
  const [reviewer, setReviewer] = useState("");
  const [action, setAction] = useState<ReviewAction | null>(null);
  const [ticked, setTicked] = useState<string[]>([]);
  const [correctTopics, setCorrectTopics] = useState<CheckedTopic[]>([]);
  const [note, setNote] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const [saving, setSaving] = useState(false);
  const formId = useId();
  const candidates = pending.proposal.candidates;

  /** Check the form, then send the decision; show what went wrong if anything did. */
  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setFailure(null);
    const built = buildReviewDecision({
      action,
      // The ticked ids in the proposal's order, whatever order they were ticked in.
      acceptIds: candidates.map((c) => c.cre_id).filter((id) => ticked.includes(id)),
      correctIds: correctTopics.map((topic) => topic.cre_id),
      reviewer,
      note,
    });
    if (!built.ok) {
      setProblem(built.problem);
      return;
    }
    setProblem(null);
    setSaving(true);
    const answer = await submitReview(pending.thread_id, built.decision);
    setSaving(false);
    if (answer.ok) {
      onDecided(answer.data);
    } else {
      setFailure(answer);
    }
  }

  /**
   * Hide the message about what is missing once the reviewer changes the form: it may no
   * longer be true, and "Save decision" checks the form again anyway.
   */
  function clearProblem() {
    setProblem(null);
  }

  /** Tick or untick one proposed topic for "accept". */
  function toggleTicked(creId: string) {
    setTicked(ticked.includes(creId) ? ticked.filter((id) => id !== creId) : [...ticked, creId]);
    clearProblem();
  }

  return (
    <form onSubmit={handleSubmit} noValidate className="panel" aria-labelledby={`${formId}-h`}>
      <h2 id={`${formId}-h`}>Review this mapping</h2>
      <p className="hint">
        Mapping <code>{pending.thread_id}</code>, waiting since{" "}
        <time dateTime={pending.created_at}>{pending.created_at}</time>.
      </p>
      <div className="field">
        <label htmlFor={`${formId}-reviewer`}>Reviewer name (required)</label>
        <input
          id={`${formId}-reviewer`}
          type="text"
          value={reviewer}
          required
          autoComplete="name"
          onChange={(event) => {
            setReviewer(event.target.value);
            clearProblem();
          }}
        />
      </div>
      <fieldset>
        <legend>Decision</legend>
        {ACTIONS.map((choice) => (
          <div key={choice.value} className="choice">
            <input
              id={`${formId}-${choice.value}`}
              type="radio"
              name={`${formId}-action`}
              value={choice.value}
              checked={action === choice.value}
              onChange={() => {
                setAction(choice.value);
                clearProblem();
              }}
            />
            <label htmlFor={`${formId}-${choice.value}`}>{choice.label}</label>
          </div>
        ))}
      </fieldset>
      {action === "accept" && (
        <AcceptChoices
          formId={formId}
          candidates={candidates}
          ticked={ticked}
          onToggle={toggleTicked}
        />
      )}
      {action === "correct" && (
        <TopicPicker
          topics={correctTopics}
          onChange={(topics) => {
            setCorrectTopics(topics);
            clearProblem();
          }}
        />
      )}
      <div className="field">
        <label htmlFor={`${formId}-note`}>Note (optional)</label>
        <textarea
          id={`${formId}-note`}
          rows={3}
          value={note}
          onChange={(event) => {
            setNote(event.target.value);
            clearProblem();
          }}
        />
      </div>
      {problem !== null && (
        <p role="alert" className="message message-error">
          {problem}
        </p>
      )}
      {failure !== null && <ApiErrorMessage status={failure.status} detail={failure.detail} />}
      <button type="submit" className="primary" disabled={saving}>
        {saving ? "Saving…" : "Save decision"}
      </button>
    </form>
  );
}

type AcceptChoicesProps = {
  formId: string;
  candidates: Candidate[];
  ticked: string[];
  onToggle: (creId: string) => void;
};

/** One checkbox per proposed topic, for "accept"; the verifier's suggestion is shown beside. */
function AcceptChoices({ formId, candidates, ticked, onToggle }: AcceptChoicesProps) {
  return (
    <fieldset>
      <legend>Topics to accept (tick one or more)</legend>
      {candidates.map((candidate) => {
        const inputId = `${formId}-accept-${candidate.cre_id}`;
        return (
          <div key={candidate.cre_id} className="choice">
            <input
              id={inputId}
              type="checkbox"
              checked={ticked.includes(candidate.cre_id)}
              onChange={() => onToggle(candidate.cre_id)}
            />
            <label htmlFor={inputId}>
              {candidate.name} ({candidate.cre_id})
              <span className="hint">
                {" "}
                suggested: {verdictLabel(candidate.verdict)}, confidence{" "}
                {formatConfidence(candidate.confidence)}
              </span>
            </label>
          </div>
        );
      })}
    </fieldset>
  );
}
