"use client";

import { useId, useState, type FormEvent } from "react";
import { mapControl, type ApiResult } from "../lib/api-client";
import { MAX_QUERY_CHARS, type MapResponse, type SavedDecision } from "../lib/api-types";
import { ApiErrorMessage } from "./ApiErrorMessage";
import styles from "./MapControl.module.css";
import { ExampleRules } from "./map/ExampleRules";
import { MapEmptyState } from "./map/MapEmptyState";
import { ElapsedSeconds, MAPPING_STATUS, ResultsSkeleton } from "./map/MappingProgress";
import { ProposalView } from "./ProposalView";
import { ReviewForm } from "./ReviewForm";
import { SavedDecisionView } from "./SavedDecisionView";

/**
 * The "Map a control" page body: a rule goes in (POST /map), the suggested topics come out,
 * and the review form for that mapping follows right below. Before the first mapping the
 * results area explains what will come back; while mapping it shows a quiet skeleton.
 */
export function MapControl() {
  const [query, setQuery] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [mapping, setMapping] = useState(false);
  const [result, setResult] = useState<ApiResult<MapResponse> | null>(null);
  const [decision, setDecision] = useState<SavedDecision | null>(null);
  const fieldId = useId();

  /** Check the rule's length (same rule as the API), then send it and keep the answer. */
  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const text = query.trim();
    if (text.length === 0 || text.length > MAX_QUERY_CHARS) {
      setProblem(`Enter a rule of 1 to ${MAX_QUERY_CHARS} characters.`);
      return;
    }
    setProblem(null);
    setResult(null);
    setDecision(null);
    setMapping(true);
    setResult(await mapControl(text));
    setMapping(false);
  }

  /** Put new text in the rule field (typed or an example) and drop an outdated message. */
  function changeQuery(text: string) {
    setQuery(text);
    setProblem(null);
  }

  return (
    <>
      <form onSubmit={handleSubmit} noValidate className={`panel ${styles.composer}`}>
        <div className={`field ${styles.field}`}>
          <label className="label" htmlFor={`${fieldId}-query`}>
            Security rule (control), in plain English
          </label>
          <textarea
            id={`${fieldId}-query`}
            className={`input ${styles.textarea}`}
            rows={5}
            value={query}
            required
            maxLength={MAX_QUERY_CHARS}
            aria-describedby={`${fieldId}-hint ${fieldId}-count`}
            onChange={(event) => changeQuery(event.target.value)}
          />
          <div className={styles.meta}>
            <p id={`${fieldId}-hint`} className={`hint ${styles.hint}`}>
              The keyword search reads only the first line, so put the key words there.
            </p>
            <p id={`${fieldId}-count`} className={styles.counter}>
              {query.length} / {MAX_QUERY_CHARS} characters
            </p>
          </div>
        </div>
        <ExampleRules onPick={changeQuery} />
        {problem !== null && (
          <p role="alert" className="message message-error">
            {problem}
          </p>
        )}
        <div className={styles.actions}>
          <button type="submit" className="btn btn-primary" disabled={mapping}>
            {mapping ? "Mapping…" : "Map this control"}
          </button>
          <p role="status" className={styles.status}>
            {statusText(mapping, result)}
          </p>
          {mapping && <ElapsedSeconds />}
        </div>
      </form>
      <div className={styles.results}>
        {mapping && <ResultsSkeleton />}
        {!mapping && result === null && <MapEmptyState />}
        {result !== null && !result.ok && (
          <ApiErrorMessage status={result.status} detail={result.detail} />
        )}
        {result !== null && result.ok && (
          <MapResult answer={result.data} decision={decision} onDecided={setDecision} />
        )}
      </div>
    </>
  );
}

/** The live status line, read out by screen readers when it changes. */
function statusText(mapping: boolean, result: ApiResult<MapResponse> | null): string {
  if (mapping) {
    return MAPPING_STATUS;
  }
  if (result !== null && result.ok && result.data.status === "pending_review") {
    const count = result.data.pending.proposal.candidates.length;
    return `Done: ${count} suggested topics, waiting for review.`;
  }
  return "";
}

type MapResultProps = {
  answer: MapResponse;
  decision: SavedDecision | null;
  onDecided: (decision: SavedDecision) => void;
};

/**
 * What POST /map answered: the proposal and its review form, then the saved decision once
 * the reviewer has decided (the proposal stays, without its "nothing is decided" note). An
 * auto-accepted answer ("decided") is shown as a decision; that cannot happen while
 * auto-accept is off.
 */
function MapResult({ answer, decision, onDecided }: MapResultProps) {
  if (answer.status === "decided") {
    return <SavedDecisionView decision={answer.decision} />;
  }
  return (
    <>
      <ProposalView proposal={answer.pending.proposal} decided={decision !== null} />
      {decision === null ? (
        <ReviewForm pending={answer.pending} onDecided={onDecided} />
      ) : (
        <SavedDecisionView decision={decision} />
      )}
    </>
  );
}
