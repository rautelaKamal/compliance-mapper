"use client";

import { useId, useState } from "react";
import type { Candidate } from "../../lib/api-types";
import { TopicDetailView } from "../TopicDetailView";
import { ConfidenceBar } from "../ui/ConfidenceBar";
import { showsConfidence } from "../ui/confidence";
import { VerdictBadge } from "../ui/VerdictBadge";
import styles from "./CandidateList.module.css";

/**
 * The candidates as a ranked list, in the order the API sent them (the final order). A
 * list, not a table, so it also fits a narrow side panel: each row is two short lines.
 */
export function CandidateList({ candidates }: { candidates: Candidate[] }) {
  return (
    <ol className={styles.list} aria-label={`Candidates in final order (${candidates.length})`}>
      {candidates.map((candidate, index) => (
        <CandidateRow key={candidate.cre_id} candidate={candidate} position={index + 1} />
      ))}
    </ol>
  );
}

type CandidateRowProps = { candidate: Candidate; position: number };

/**
 * One candidate: its rank, name and id, then the verifier's verdict and confidence and the
 * search's own rank (reviewers compare the two orders). The confidence is shown only for
 * "match" and "related" (showsConfidence). OpenCRE topics have no description: a topic's
 * text is the sections of standards linked to it, so "Show" opens those (GET /topics/{id})
 * under the row, without the topic's name and id again: the row already shows both. They
 * load only when opened, and again on each opening.
 */
function CandidateRow({ candidate, position }: CandidateRowProps) {
  const [open, setOpen] = useState(false);
  const detailsId = useId();
  const verb = open ? "Hide" : "Show";
  return (
    <li className={open ? `${styles.item} ${styles.open}` : styles.item}>
      {/* The spaces between the parts keep the row readable as text, e.g. to screen readers. */}
      <div className={styles.row}>
        <span className={styles.rank}>{position}</span>{" "}
        <span className={styles.topic}>
          <span className={styles.name}>{candidate.name}</span>{" "}
          <code className={styles.id}>{candidate.cre_id}</code>
        </span>{" "}
        <span className={styles.signals}>
          <span className={styles.verdict}>
            <VerdictBadge verdict={candidate.verdict} />
          </span>{" "}
          {/* Always in the row, empty for "no match" and "not judged", so the search ranks
              still line up from row to row. */}
          <span className={styles.confidence}>
            {showsConfidence(candidate.verdict) && (
              <ConfidenceBar confidence={candidate.confidence} />
            )}
          </span>{" "}
          <span className={styles.searchRank}>search rank {candidate.retriever_rank}</span>
        </span>{" "}
        {/* The label starts with the visible word, so speech commands still match it. */}
        <button
          type="button"
          className={`btn btn-ghost btn-sm ${styles.toggle}`}
          aria-expanded={open}
          aria-controls={detailsId}
          aria-label={`${verb} sections of ${candidate.name}`}
          onClick={() => setOpen(!open)}
        >
          {verb}
          <span className={styles.chevron} aria-hidden="true" />
        </button>
      </div>
      {/* Always in the page, so aria-controls points at something; hidden while closed. */}
      <div id={detailsId} className={styles.details} hidden={!open}>
        {open && <TopicDetailView creId={candidate.cre_id} headingLevel={3} showTitle={false} />}
      </div>
    </li>
  );
}
