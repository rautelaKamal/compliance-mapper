"use client";

import { useEffect, useId, useRef } from "react";
import type { SavedDecision } from "../lib/api-types";
import { actionLabel } from "../lib/format";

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
    <section aria-labelledby={headingId} className="panel message-success">
      <h2 id={headingId} ref={headingRef} tabIndex={-1}>
        Decision saved
      </h2>
      <dl className="facts">
        <dt>Control</dt>
        <dd className="query-text">{decision.query}</dd>
        <dt>Action</dt>
        <dd>{actionLabel(decision.action)}</dd>
        <dt>Topic ids</dt>
        <dd>{decision.cre_ids.length === 0 ? "none" : decision.cre_ids.join(", ")}</dd>
        <dt>Reviewer</dt>
        <dd>{decision.reviewer}</dd>
        <dt>Note</dt>
        <dd>{decision.note ?? "none"}</dd>
        <dt>Decided at</dt>
        <dd>
          <time dateTime={decision.decided_at}>{decision.decided_at}</time>
        </dd>
        <dt>Mapping</dt>
        <dd>
          <code>{decision.thread_id}</code>
        </dd>
      </dl>
    </section>
  );
}
