"use client";

import { useEffect, useId, useRef } from "react";
import type { PendingReview, SavedDecision } from "../../lib/api-types";
import { ageLabel, exactTimeLabel } from "../../lib/age";
import { ProposalView } from "../ProposalView";
import { ReviewForm } from "../ReviewForm";
import styles from "./ReviewPanel.module.css";

type Props = {
  item: PendingReview;
  // The time the age is counted to; null before the queue has loaded.
  now: Date | null;
  // Close the panel (Close button or Esc); the parent puts focus back on the row.
  onClose: () => void;
  onDecided: (decision: SavedDecision) => void;
};

/**
 * The review panel for one pending mapping: the full rule, how long it has waited, the
 * proposal and the review form. A side panel on wide screens, a full-screen sheet on small
 * ones (ReviewPanel.module.css).
 *
 * It is a modal dialog: a scrim covers the page, the parent makes the page behind `inert`,
 * and Tab is kept inside, so keyboard focus can never land on something the panel hides.
 * On open, focus moves to the panel's heading; Esc or the Close button closes it.
 */
export function ReviewPanel({ item, now, onClose, onDecided }: Props) {
  const headingId = useId();
  const ruleId = useId();
  const headingRef = useRef<HTMLHeadingElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);

  // Move focus into the panel when it opens, so the keyboard and screen readers start here.
  useEffect(() => {
    headingRef.current?.focus();
  }, []);

  // The parent makes the queue inert; the rest of the frame (skip link, top bar, footer)
  // sits outside the parent, so the panel makes every other top-level part of the page
  // inert while it is open, and undoes exactly that when it closes. Otherwise focus could
  // reach the skip link behind the scrim, and screen readers could browse the top bar.
  useEffect(() => {
    const panel = panelRef.current;
    if (panel === null) {
      return;
    }
    const others = Array.from(document.body.children).filter(
      (element) => !element.contains(panel) && !element.hasAttribute("inert"),
    );
    others.forEach((element) => element.setAttribute("inert", ""));
    return () => others.forEach((element) => element.removeAttribute("inert"));
  }, []);

  // Esc closes the panel; Tab and Shift+Tab wrap around inside it. One listener on the
  // document, so Esc works wherever focus is in the panel.
  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent) {
      if (event.defaultPrevented) {
        return; // something inside the panel already used this key
      }
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      } else if (event.key === "Tab" && panelRef.current !== null) {
        keepTabInside(panelRef.current, event);
      }
    }
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [onClose]);

  return (
    <>
      {/* The scrim: shows the page behind is paused. It has no click action on purpose, so
          a stray click cannot throw away a half-filled review form. Esc and Close do close
          the panel, and an unsaved form is then dropped: they are deliberate actions. */}
      <div className={styles.scrim} aria-hidden="true" />
      <div
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={headingId}
        aria-describedby={ruleId}
        className={styles.panel}
      >
        <div className={styles.header}>
          <h2 id={headingId} ref={headingRef} tabIndex={-1} className={styles.heading}>
            Review mapping
          </h2>
          {/* The label starts with the visible word, so speech commands still match it. */}
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            aria-label="Close review panel"
            onClick={onClose}
          >
            Close
          </button>
        </div>
        <div className={styles.body}>
          <p id={ruleId} className={styles.rule}>
            {item.proposal.query}
          </p>
          <p className={styles.meta}>
            Waiting since{" "}
            <time dateTime={item.created_at}>{exactTimeLabel(item.created_at)}</time>
            {now !== null && ` (${ageLabel(item.created_at, now)})`}
          </p>
          <ProposalView proposal={item.proposal} showQuery={false} />
          {/* The form leaves out its own "waiting since": the line above already says it. */}
          <ReviewForm pending={item} onDecided={onDecided} showWaitingSince={false} />
        </div>
      </div>
    </>
  );
}

// What Tab can reach inside the panel. Disabled controls and tabindex="-1" (the heading)
// are left out, as the browser leaves them out of the Tab order.
const TABBABLE =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

/**
 * Keep Tab inside `panel`: Tab on the last control goes to the first, Shift+Tab on the first
 * (or on the heading above it) goes to the last. If focus is somewhere outside the panel,
 * Tab brings it back in. Every other Tab is left to the browser.
 */
function keepTabInside(panel: HTMLElement, event: KeyboardEvent) {
  const tabbable = Array.from(panel.querySelectorAll<HTMLElement>(TABBABLE));
  if (tabbable.length === 0) {
    event.preventDefault();
    return;
  }
  const first = tabbable[0];
  const last = tabbable[tabbable.length - 1];
  const active = document.activeElement;
  const inside = active instanceof HTMLElement && panel.contains(active);
  const index = inside ? tabbable.indexOf(active) : -1;
  if (event.shiftKey) {
    if (!inside || index <= 0) {
      event.preventDefault();
      last.focus();
    }
  } else if (!inside || index === tabbable.length - 1) {
    event.preventDefault();
    first.focus();
  }
}
