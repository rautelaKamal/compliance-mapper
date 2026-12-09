"use client";

import { useEffect, useState } from "react";
import { listPending, type ApiResult } from "../lib/api-client";
import type { PendingReview, SavedDecision } from "../lib/api-types";
import { ApiErrorMessage } from "./ApiErrorMessage";
import { ProposalView } from "./ProposalView";
import { ReviewForm } from "./ReviewForm";
import { SavedDecisionView } from "./SavedDecisionView";

/**
 * The "Review queue" page body: the mappings waiting for a human (GET /review, oldest
 * first). One at a time can be opened to see its proposal and decide on it; a decided
 * mapping leaves the list and its saved decision is shown at the top.
 */
export function ReviewQueue() {
  // Bumped by "Refresh" to load the queue again.
  const [loadCount, setLoadCount] = useState(0);
  // null while the first load runs.
  const [queue, setQueue] = useState<ApiResult<PendingReview[]> | null>(null);
  const [openId, setOpenId] = useState<string | null>(null);
  const [saved, setSaved] = useState<SavedDecision[]>([]);

  useEffect(() => {
    // Ignore an answer that arrives after the page is gone or a newer load started.
    let current = true;
    listPending().then((answer) => {
      if (current) {
        setQueue(answer);
      }
    });
    return () => {
      current = false;
    };
  }, [loadCount]);

  /**
   * Keep the saved decision for display and close the form it came from.
   *
   * A save can finish after the reviewer closed that form and opened another one, so both
   * updates start from the current state, not from the state when the save began: two
   * saves that finish out of order both stay saved, and a late one closes only its own form.
   */
  function handleDecided(decision: SavedDecision) {
    setSaved((current) => [decision, ...current]);
    setOpenId((current) => (current === decision.thread_id ? null : current));
  }

  const decidedIds = saved.map((decision) => decision.thread_id);
  return (
    <>
      <button type="button" onClick={() => setLoadCount(loadCount + 1)}>
        Refresh the queue
      </button>
      {saved.map((decision) => (
        <SavedDecisionView key={decision.thread_id} decision={decision} />
      ))}
      {queue === null && <p role="status">Loading the review queue…</p>}
      {queue !== null && !queue.ok && (
        <ApiErrorMessage status={queue.status} detail={queue.detail} />
      )}
      {queue !== null && queue.ok && (
        <QueueList
          items={queue.data.filter((item) => !decidedIds.includes(item.thread_id))}
          openId={openId}
          onToggle={(threadId) => setOpenId(openId === threadId ? null : threadId)}
          onDecided={handleDecided}
        />
      )}
    </>
  );
}

type QueueListProps = {
  items: PendingReview[];
  openId: string | null;
  onToggle: (threadId: string) => void;
  onDecided: (decision: SavedDecision) => void;
};

/** The pending mappings in the order the API sent them (oldest first), or "none waiting". */
function QueueList({ items, openId, onToggle, onDecided }: QueueListProps) {
  if (items.length === 0) {
    return <p>No mappings are waiting for review.</p>;
  }
  return (
    <ol className="queue" aria-label="Mappings waiting for review">
      {items.map((item) => (
        <QueueItem
          key={item.thread_id}
          item={item}
          open={openId === item.thread_id}
          onToggle={() => onToggle(item.thread_id)}
          onDecided={onDecided}
        />
      ))}
    </ol>
  );
}

type QueueItemProps = {
  item: PendingReview;
  open: boolean;
  onToggle: () => void;
  onDecided: (decision: SavedDecision) => void;
};

/** One pending mapping: its rule and a summary; opened, its proposal and review form. */
function QueueItem({ item, open, onToggle, onDecided }: QueueItemProps) {
  const proposal = item.proposal;
  return (
    <li className="panel">
      <p className="query-text">{proposal.query}</p>
      <p className="hint">
        Waiting since <time dateTime={item.created_at}>{item.created_at}</time> ·{" "}
        {proposal.candidates.length} candidates ·{" "}
        {proposal.verifier === null ? "no verifier verdicts" : `verifier ${proposal.verifier}`}
        {/* The verifier's "none of these fits" answer, in words, so it stands out in the list. */}
        {proposal.none_fit === true && (
          <>
            {" · "}
            <span className="badge-warning">verifier: no candidate fits</span>
          </>
        )}
      </p>
      <button
        type="button"
        aria-expanded={open}
        aria-label={`${open ? "Close" : "Review"} mapping ${item.thread_id}`}
        onClick={onToggle}
      >
        {open ? "Close" : "Review"}
      </button>
      {open && (
        <>
          <ProposalView proposal={proposal} />
          <ReviewForm pending={item} onDecided={onDecided} />
        </>
      )}
    </li>
  );
}
