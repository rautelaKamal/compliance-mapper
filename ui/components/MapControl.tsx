"use client";

import { useId, useState, type FormEvent } from "react";
import { mapControl, type ApiResult } from "../lib/api-client";
import { MAX_QUERY_CHARS, type MapResponse, type SavedDecision } from "../lib/api-types";
import { ApiErrorMessage } from "./ApiErrorMessage";
import { ProposalView } from "./ProposalView";
import { ReviewForm } from "./ReviewForm";
import { SavedDecisionView } from "./SavedDecisionView";

/**
 * The "Map a control" page body: a rule goes in (POST /map), the suggested topics come out,
 * and the review form for that mapping follows right below.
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

  return (
    <>
      <form onSubmit={handleSubmit} noValidate className="panel">
        <div className="field">
          <label htmlFor={`${fieldId}-query`}>Security rule (control), in plain English</label>
          <textarea
            id={`${fieldId}-query`}
            rows={5}
            value={query}
            required
            maxLength={MAX_QUERY_CHARS}
            aria-describedby={`${fieldId}-hint`}
            onChange={(event) => setQuery(event.target.value)}
          />
          <p id={`${fieldId}-hint`} className="hint">
            1 to {MAX_QUERY_CHARS} characters ({query.length} used). The keyword search reads only
            the first line, so put the key words there.
          </p>
        </div>
        {problem !== null && (
          <p role="alert" className="message message-error">
            {problem}
          </p>
        )}
        <button type="submit" className="primary" disabled={mapping}>
          {mapping ? "Mapping…" : "Map this control"}
        </button>
        <p role="status" className="hint">
          {statusText(mapping, result)}
        </p>
      </form>
      {result !== null && !result.ok && (
        <ApiErrorMessage status={result.status} detail={result.detail} />
      )}
      {result !== null && result.ok && (
        <MapResult answer={result.data} decision={decision} onDecided={setDecision} />
      )}
    </>
  );
}

/** The live status line, read out by screen readers when it changes. */
function statusText(mapping: boolean, result: ApiResult<MapResponse> | null): string {
  if (mapping) {
    return "Mapping… the search and the LLM verifier can take a minute.";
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
