"use client";

import { useId } from "react";
import type { MappingProposal } from "../lib/api-types";
import { CandidateList } from "./map/CandidateList";
import styles from "./ProposalView.module.css";

type ProposalViewProps = { proposal: MappingProposal; decided?: boolean; showQuery?: boolean };

/**
 * Shows one proposal: the rule, the short "unreviewed" note, the verifier's "no good fit"
 * banner if it gave one, who judged the candidates (or why nobody did), and the candidates
 * as a ranked list in their final order. `decided` is true once a reviewer's decision on it
 * was saved, so the note no longer says that nothing is decided. `showQuery` is false where
 * the rule is already shown just above (the review panel), so it is not repeated.
 */
export function ProposalView({ proposal, decided = false, showQuery = true }: ProposalViewProps) {
  const headingId = useId();
  return (
    <section aria-labelledby={headingId} className={styles.proposal}>
      <div className={styles.header}>
        <h2 id={headingId} className={styles.title}>
          Suggested topics
        </h2>
        {showQuery && (
          <p className={styles.query}>
            <span className={styles.queryLabel}>Control:</span>{" "}
            <span className={styles.queryText}>{proposal.query}</span>
          </p>
        )}
        <UnreviewedNote autoAcceptThreshold={proposal.auto_accept_threshold} decided={decided} />
      </div>
      <NoneFitWarning noneFit={proposal.none_fit} decided={decided} />
      <VerifierStatus verifier={proposal.verifier} verifierError={proposal.verifier_error} />
      <CandidateList candidates={proposal.candidates} />
    </section>
  );
}

type UnreviewedNoteProps = { autoAcceptThreshold: number | null; decided: boolean };

/**
 * The short, plain note that nothing here is decided yet. It is shown with every proposal
 * because auto-accept is off: a human must accept, reject or correct each mapping. Once the
 * reviewer's decision is saved (`decided`), that would be false, so only the sentence about
 * the LLM verifier's suggestions stays.
 */
export function UnreviewedNote({ autoAcceptThreshold, decided }: UnreviewedNoteProps) {
  if (decided) {
    return (
      <p className={styles.note}>
        <span className={styles.noteLabel}>Reviewed suggestions</span>{" "}
        <span>
          The verdicts and confidences come from an LLM verifier: they are suggestions, not
          answers.
        </span>
      </p>
    );
  }
  return (
    <p className={styles.note}>
      <span className={styles.noteLabel}>Unreviewed suggestions</span>{" "}
      <span>
        Nothing here is decided until a reviewer accepts, rejects or corrects it.{" "}
        {autoAcceptThreshold === null
          ? "Auto-accept is off, so every mapping waits for a human."
          : `Auto-accept threshold: ${autoAcceptThreshold}.`}
      </span>
    </p>
  );
}

type VerifierStatusProps = { verifier: string | null; verifierError: string | null };

/**
 * One quiet line naming the LLM verifier that judged the candidates (and saying its verdicts
 * are suggestions), or, when none gave a usable answer, a warning that says why and that
 * the candidates are in search order without verdicts.
 */
export function VerifierStatus({ verifier, verifierError }: VerifierStatusProps) {
  if (verifier !== null) {
    return (
      <p className={styles.verifier}>
        Verdicts and confidences suggested by the LLM verifier{" "}
        <code className={styles.model}>{verifier}</code>, in its final order.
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
 * The amber banner shown when the LLM verifier says no candidate fits (`none_fit` true);
 * `false` and `null` show nothing. Its label is written out, so it reads without colour.
 * Once the reviewer's decision is saved (`decided`), the advice on what to do is left out.
 */
export function NoneFitWarning({ noneFit, decided = false }: NoneFitWarningProps) {
  if (noneFit !== true) {
    return null;
  }
  return (
    <div className="message message-warning">
      <p className="message-title">
        <span className="visually-hidden">Warning: </span>No good fit
      </p>
      <p>
        {decided
          ? "The AI thinks none of these fit."
          : "The AI thinks none of these fit; consider searching manually."}
      </p>
    </div>
  );
}
