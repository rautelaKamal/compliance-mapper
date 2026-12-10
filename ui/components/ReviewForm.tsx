"use client";

import { useId, useState, type FormEvent } from "react";
import { submitReview, type ApiFailure } from "../lib/api-client";
import type { Candidate, PendingReview, ReviewAction, SavedDecision } from "../lib/api-types";
import { exactTimeLabel } from "../lib/age";
import { buildReviewDecision } from "../lib/review-request";
import { ApiErrorMessage } from "./ApiErrorMessage";
import styles from "./ReviewForm.module.css";
import { TopicPicker, type CheckedTopic } from "./TopicPicker";
import { ConfidenceText } from "./ui/ConfidenceBar";
import { showsConfidence } from "./ui/confidence";
import { VerdictBadge } from "./ui/VerdictBadge";

type Props = {
  pending: PendingReview;
  onDecided: (decision: SavedDecision) => void;
  // Whether the line under the title also says since when the mapping has waited (default
  // true, the Map page). The review panel passes false: it already says so above.
  showWaitingSince?: boolean;
};

// The three choices, each with a short line on what it means (ReviewDecision in
// live_models.py). The label is the first word, so "Accept", "Reject" and "Correct" are
// what a screen reader or a speech command hears first.
const ACTIONS: { value: ReviewAction; label: string; hint: string }[] = [
  { value: "accept", label: "Accept", hint: "Tick the proposed topics that are right" },
  { value: "reject", label: "Reject", hint: "None of the proposed topics fits" },
  { value: "correct", label: "Correct", hint: "Name the right topic ids yourself" },
];

/**
 * The reviewer's decision on one pending mapping: accept / reject / correct, the topic ids
 * that go with it, the reviewer's name and an optional note. It sends
 * POST /review/{thread_id} and calls onDecided with the saved decision; API errors (404,
 * 409, 422, ...) are shown in the form. The mapping's id is always shown: reviewers use it.
 */
export function ReviewForm({ pending, onDecided, showWaitingSince = true }: Props) {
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
    <form
      onSubmit={handleSubmit}
      noValidate
      className={`panel ${styles.form}`}
      aria-labelledby={`${formId}-h`}
    >
      <div className={styles.head}>
        <h2 id={`${formId}-h`} className={styles.title}>
          Review this mapping
        </h2>
        {/* "Mapping <id>, waiting since <time>." or, without the time, "Mapping <id>." */}
        <p className={styles.meta}>
          Mapping <code className={styles.mono}>{pending.thread_id}</code>
          {showWaitingSince && (
            <>
              , waiting since{" "}
              <time dateTime={pending.created_at}>{exactTimeLabel(pending.created_at)}</time>
            </>
          )}
          .
        </p>
      </div>
      <fieldset className={styles.group}>
        <legend className={styles.legend}>Decision</legend>
        <div className={styles.segments}>
          {ACTIONS.map((choice) => (
            <label
              key={choice.value}
              htmlFor={`${formId}-${choice.value}`}
              className={styles.segment}
            >
              <span className={styles.segmentTop}>
                <input
                  id={`${formId}-${choice.value}`}
                  className={styles.radio}
                  type="radio"
                  name={`${formId}-action`}
                  value={choice.value}
                  checked={action === choice.value}
                  onChange={() => {
                    setAction(choice.value);
                    clearProblem();
                  }}
                />
                <span className={styles.segmentLabel}>{choice.label}</span>
              </span>{" "}
              <span className={styles.segmentHint}>{choice.hint}</span>
            </label>
          ))}
        </div>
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
        <label className="label" htmlFor={`${formId}-reviewer`}>
          Reviewer name (required)
        </label>
        <input
          id={`${formId}-reviewer`}
          className="input"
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
      <div className="field">
        <label className="label" htmlFor={`${formId}-note`}>
          Note (optional)
        </label>
        <textarea
          id={`${formId}-note`}
          className={`input ${styles.note}`}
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
      <div className={styles.actions}>
        <button type="submit" className="btn btn-primary" disabled={saving}>
          {saving ? "Saving…" : "Save decision"}
        </button>
      </div>
    </form>
  );
}

type AcceptChoicesProps = {
  formId: string;
  candidates: Candidate[];
  ticked: string[];
  onToggle: (creId: string) => void;
};

/**
 * One checkbox per proposed topic, for "accept"; the verifier's suggestion is shown beside:
 * its verdict, and its confidence only for "match" and "related" (showsConfidence).
 */
function AcceptChoices({ formId, candidates, ticked, onToggle }: AcceptChoicesProps) {
  return (
    <fieldset className={styles.group}>
      <legend className={styles.legend}>Topics to accept (tick one or more)</legend>
      <ul className={styles.checks}>
        {candidates.map((candidate) => {
          const inputId = `${formId}-accept-${candidate.cre_id}`;
          return (
            <li key={candidate.cre_id} className={styles.check}>
              <input
                id={inputId}
                className={styles.checkbox}
                type="checkbox"
                checked={ticked.includes(candidate.cre_id)}
                onChange={() => onToggle(candidate.cre_id)}
              />
              <label htmlFor={inputId} className={styles.checkLabel}>
                <span className={styles.checkName}>
                  {candidate.name} <span className={styles.mono}>({candidate.cre_id})</span>
                </span>{" "}
                <span className={styles.checkSuggestion}>
                  <span className="visually-hidden">suggested: </span>
                  <VerdictBadge verdict={candidate.verdict} />{" "}
                  {/* Always there, empty without a confidence, so the badges line up. */}
                  <span className={styles.checkConfidence}>
                    {showsConfidence(candidate.verdict) && (
                      <ConfidenceText confidence={candidate.confidence} />
                    )}
                  </span>
                </span>
              </label>
            </li>
          );
        })}
      </ul>
    </fieldset>
  );
}
