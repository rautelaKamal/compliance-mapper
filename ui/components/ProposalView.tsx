"use client";

import { Fragment, useId, useState } from "react";
import type { Candidate, MappingProposal } from "../lib/api-types";
import { formatConfidence, verdictLabel } from "../lib/format";
import { TopicDetailView } from "./TopicDetailView";

// Columns of the candidate table, so a details row can span all of them.
const COLUMN_COUNT = 7;

type ProposalViewProps = { proposal: MappingProposal; decided?: boolean };

/**
 * Shows one proposal: the "unreviewed" warning, who judged the candidates (or why nobody
 * did), the verifier's "no candidate fits" warning if it gave one, and the candidates in
 * their final order. `decided` is true once a reviewer's decision on it was saved, so the
 * warning no longer says that nothing is decided.
 */
export function ProposalView({ proposal, decided = false }: ProposalViewProps) {
  const headingId = useId();
  return (
    <section aria-labelledby={headingId} className="panel">
      <h2 id={headingId}>Suggested topics</h2>
      <UnreviewedNote autoAcceptThreshold={proposal.auto_accept_threshold} decided={decided} />
      <p className="query-text">
        <strong>Control:</strong> {proposal.query}
      </p>
      <VerifierStatus verifier={proposal.verifier} verifierError={proposal.verifier_error} />
      <NoneFitWarning noneFit={proposal.none_fit} decided={decided} />
      <CandidateTable candidates={proposal.candidates} />
    </section>
  );
}

type UnreviewedNoteProps = { autoAcceptThreshold: number | null; decided: boolean };

/**
 * The plain warning that nothing here is decided yet. It is shown with every proposal
 * because auto-accept is off: a human must accept, reject or correct each mapping. Once the
 * reviewer's decision is saved (`decided`), that would be false, so only the sentence about
 * the LLM verifier's suggestions stays.
 */
export function UnreviewedNote({ autoAcceptThreshold, decided }: UnreviewedNoteProps) {
  if (decided) {
    return (
      <div className="message message-warning">
        <p className="message-title">Reviewed suggestions</p>
        <p>
          The verdicts and confidences come from an LLM verifier: they are suggestions, not
          answers.
        </p>
      </div>
    );
  }
  return (
    <div className="message message-warning">
      <p className="message-title">Unreviewed suggestions</p>
      <p>
        Nothing here is decided until a reviewer accepts, rejects or corrects it.{" "}
        {autoAcceptThreshold === null
          ? "Auto-accept is off, so every mapping waits for a human."
          : `Auto-accept threshold: ${autoAcceptThreshold}.`}{" "}
        The verdicts and confidences come from an LLM verifier: they are suggestions too, not
        answers.
      </p>
    </div>
  );
}

type VerifierStatusProps = { verifier: string | null; verifierError: string | null };

/**
 * Says which LLM verifier judged the candidates, or, when none gave a usable answer, why
 * not and that the candidates are in search order without verdicts.
 */
export function VerifierStatus({ verifier, verifierError }: VerifierStatusProps) {
  if (verifier !== null) {
    return (
      <p>
        Verdicts suggested by the LLM verifier <code>{verifier}</code>. The candidates are in
        its final order.
      </p>
    );
  }
  return (
    <div className="message message-warning">
      <p className="message-title">No verifier verdicts</p>
      <p>Verifier error: {verifierError ?? "no reason given"}</p>
      <p>The candidates are in search (retriever) order, without verdicts.</p>
    </div>
  );
}

type NoneFitWarningProps = { noneFit: boolean | null; decided?: boolean };

/**
 * Warns when the LLM verifier says no candidate fits (`none_fit` true); otherwise nothing.
 * Once the reviewer's decision is saved (`decided`), the advice on what to decide is left out.
 */
export function NoneFitWarning({ noneFit, decided = false }: NoneFitWarningProps) {
  if (noneFit !== true) {
    return null;
  }
  return (
    <div className="message message-warning">
      <p className="message-title">Verifier: no candidate fits</p>
      <p>
        The LLM verifier says none of these topics fits this control. Like its verdicts, this
        is a suggestion, not an answer
        {decided
          ? "."
          : ": check the candidates, and reject or correct the mapping if none of them fits."}
      </p>
    </div>
  );
}

/** The candidates as a table, one row each, in the order the API sent them. */
function CandidateTable({ candidates }: { candidates: Candidate[] }) {
  return (
    <div className="table-scroll">
      <table>
        <caption>Candidates in final order ({candidates.length})</caption>
        <thead>
          <tr>
            <th scope="col">#</th>
            <th scope="col">Topic</th>
            <th scope="col">Topic id</th>
            <th scope="col">Suggested verdict</th>
            <th scope="col">Confidence</th>
            <th scope="col">Retriever rank</th>
            <th scope="col">Linked sections</th>
          </tr>
        </thead>
        <tbody>
          {candidates.map((candidate, index) => (
            <CandidateRow key={candidate.cre_id} candidate={candidate} position={index + 1} />
          ))}
        </tbody>
      </table>
    </div>
  );
}

type CandidateRowProps = { candidate: Candidate; position: number };

/**
 * One candidate. Its button opens a second row with the topic's details (GET /topics/{id}),
 * so the reviewer can read the linked sections without leaving the page.
 */
function CandidateRow({ candidate, position }: CandidateRowProps) {
  const [open, setOpen] = useState(false);
  return (
    <Fragment>
      <tr>
        <td>{position}</td>
        <td>{candidate.name}</td>
        <td>
          <code>{candidate.cre_id}</code>
        </td>
        <td>
          <span className={`verdict verdict-${candidate.verdict ?? "none"}`}>
            {verdictLabel(candidate.verdict)}
          </span>
        </td>
        <td>{formatConfidence(candidate.confidence)}</td>
        <td>{candidate.retriever_rank}</td>
        <td>
          {/* The label starts with the visible word, so speech commands still match it. */}
          <button
            type="button"
            aria-expanded={open}
            aria-label={`${open ? "Hide" : "Show"} sections of ${candidate.name}`}
            onClick={() => setOpen(!open)}
          >
            {open ? "Hide" : "Show"}
          </button>
        </td>
      </tr>
      {open && (
        <tr>
          <td colSpan={COLUMN_COUNT}>
            <TopicDetailView creId={candidate.cre_id} headingLevel={3} />
          </td>
        </tr>
      )}
    </Fragment>
  );
}
