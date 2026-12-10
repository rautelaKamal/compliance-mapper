"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { listPending, type ApiResult } from "../lib/api-client";
import type { PendingReview, SavedDecision } from "../lib/api-types";
import { ApiErrorMessage } from "./ApiErrorMessage";
import { SavedDecisionView } from "./SavedDecisionView";
import { QueueRow } from "./review/QueueRow";
import { ReviewPanel } from "./review/ReviewPanel";
import styles from "./ReviewQueue.module.css";

// How often the "3 min ago" ages are brought up to date while the page stays open.
const AGE_TICK_MS = 60 * 1000;

/**
 * The "Review queue" page body: the mappings waiting for a human (GET /review, oldest
 * first) as a list of rows. Opening a row shows its proposal and review form in a side
 * panel; a decided mapping leaves the list and its saved decision is shown above it.
 */
export function ReviewQueue() {
  // Bumped by "Refresh" to load the queue again.
  const [loadCount, setLoadCount] = useState(0);
  // null while the first load runs.
  const [queue, setQueue] = useState<ApiResult<PendingReview[]> | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  // The time the ages are counted to: set when the queue arrives, then once a minute.
  const [now, setNow] = useState<Date | null>(null);
  const [openId, setOpenId] = useState<string | null>(null);
  const [saved, setSaved] = useState<SavedDecision[]>([]);
  // The row button that opened the panel, so closing the panel can put focus back on it.
  const openerRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    // Ignore an answer that arrives after the page is gone or a newer load started.
    let current = true;
    listPending().then((answer) => {
      if (current) {
        setQueue(answer);
        setRefreshing(false);
        setNow(new Date());
      }
    });
    return () => {
      current = false;
    };
  }, [loadCount]);

  useEffect(() => {
    const timer = setInterval(() => setNow(new Date()), AGE_TICK_MS);
    return () => clearInterval(timer);
  }, []);

  /** Load the queue again; the status line says so until the answer arrives. */
  function refresh() {
    setRefreshing(true);
    setLoadCount(loadCount + 1);
  }

  /** Open one mapping's review panel and remember the row that opened it. */
  function openPanel(threadId: string, button: HTMLButtonElement) {
    openerRef.current = button;
    setOpenId(threadId);
  }

  /**
   * Close the panel (Close button or Esc) and put focus back on the row that opened it.
   * flushSync applies the close at once, so the list is no longer inert when it is focused.
   */
  function closePanel() {
    flushSync(() => setOpenId(null));
    openerRef.current?.focus();
  }

  /**
   * Keep the saved decision for display and close the panel it came from.
   *
   * A save can finish after the reviewer closed that panel and opened another one, so both
   * updates start from the current state, not from the state when the save began: two
   * saves that finish out of order both stay saved, and a late one closes only its own
   * panel. Focus is not put back on the row (it has left the list): the saved decision's
   * heading takes it.
   */
  function handleDecided(decision: SavedDecision) {
    setSaved((current) => [decision, ...current]);
    setOpenId((current) => (current === decision.thread_id ? null : current));
  }

  const decidedIds = saved.map((decision) => decision.thread_id);
  const waiting =
    queue !== null && queue.ok
      ? queue.data.filter((item) => !decidedIds.includes(item.thread_id))
      : null;
  const openItem = waiting?.find((item) => item.thread_id === openId) ?? null;

  return (
    <>
      {/* While the panel is open, everything behind it is inert: no focus, no clicks, and
          screen readers skip it, as with a native modal dialog. */}
      <div className={styles.queue} inert={openItem !== null}>
        <div className={styles.toolbar}>
          <p role="status" className={styles.status}>
            {statusText(queue, waiting, refreshing)}
          </p>
          <button type="button" className="btn btn-secondary btn-sm" onClick={refresh}>
            Refresh the queue
          </button>
        </div>
        {saved.length > 0 && (
          <div className={styles.saved}>
            {saved.map((decision) => (
              <SavedDecisionView key={decision.thread_id} decision={decision} />
            ))}
          </div>
        )}
        {queue !== null && !queue.ok && (
          <ApiErrorMessage status={queue.status} detail={queue.detail} />
        )}
        {waiting !== null && waiting.length === 0 && <EmptyQueue />}
        {waiting !== null && waiting.length > 0 && (
          <ol className={styles.list} aria-label="Mappings waiting for review">
            {waiting.map((item) => (
              <QueueRow
                key={item.thread_id}
                item={item}
                now={now}
                open={item.thread_id === openId}
                onOpen={openPanel}
              />
            ))}
          </ol>
        )}
      </div>
      {openItem !== null && (
        <ReviewPanel
          key={openItem.thread_id}
          item={openItem}
          now={now}
          onClose={closePanel}
          onDecided={handleDecided}
        />
      )}
    </>
  );
}

/**
 * The status line above the list (a role="status" region, so screen readers hear it
 * change): loading, refreshing, or how many mappings are waiting. Empty after an error,
 * which has its own alert.
 */
function statusText(
  queue: ApiResult<PendingReview[]> | null,
  waiting: PendingReview[] | null,
  refreshing: boolean,
): string {
  if (queue === null) {
    return "Loading the review queue…";
  }
  if (refreshing) {
    return "Refreshing the queue…";
  }
  if (waiting === null) {
    return "";
  }
  return `${waiting.length} ${waiting.length === 1 ? "mapping" : "mappings"} waiting`;
}

/** What the page shows when nothing is waiting: one calm line and the way to add one. */
function EmptyQueue() {
  return (
    <div className={styles.empty}>
      <p className={styles.emptyText}>Nothing to review. Map a control to add one</p>
      <Link href="/" className="btn btn-primary">
        Map a control
      </Link>
    </div>
  );
}
