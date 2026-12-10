"use client";

import { useEffect, useId, useRef } from "react";
import { exactTimeLabel } from "../lib/age";
import type { SavedDecision } from "../lib/api-types";
import { actionLabel } from "../lib/format";
import styles from "./SavedDecisionView.module.css";

/**
 * Shows a decision the API saved. Its heading takes keyboard focus when it appears, because
 * the form the reviewer was using has just disappeared.
 */
export function SavedDecisionView({ decision }: { decision: SavedDecision }) {
  const headingRef = useRef<HTMLHeadingElement>(null);
  const headingId = useId();

  useEffect(() => {
    headingRef.current?.focus();
  }, []);

  return (
    <section aria-labelledby={headingId} className={`panel ${styles.saved}`}>
      <h2 id={headingId} ref={headingRef} tabIndex={-1} className={styles.title}>
        Decision saved
      </h2>
      <dl className={styles.facts}>
        <dt>Control</dt>
        <dd className={styles.query}>{decision.query}</dd>
        <dt>Action</dt>
        <dd>{actionLabel(decision.action)}</dd>
        <dt>Topic ids</dt>
        <dd className={styles.mono}>
          {decision.cre_ids.length === 0 ? "none" : decision.cre_ids.join(", ")}
        </dd>
        <dt>Reviewer</dt>
        <dd>{decision.reviewer}</dd>
        <dt>Note</dt>
        <dd className={styles.query}>{decision.note ?? "none"}</dd>
        <dt>Decided at</dt>
        <dd>
          <time dateTime={decision.decided_at}>{exactTimeLabel(decision.decided_at)}</time>
        </dd>
        <dt>Mapping</dt>
        <dd>
          <code className={styles.mono}>{decision.thread_id}</code>
        </dd>
      </dl>
    </section>
  );
}
