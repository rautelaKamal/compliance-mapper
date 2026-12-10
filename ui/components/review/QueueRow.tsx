import type { PendingReview } from "../../lib/api-types";
import { ageLabel, exactTimeLabel } from "../../lib/age";
import { VerdictBadge } from "../ui/VerdictBadge";
import styles from "./QueueRow.module.css";

type Props = {
  item: PendingReview;
  // The time the ages are counted to; null before the queue has loaded.
  now: Date | null;
  // True while this row's review panel is open.
  open: boolean;
  // Open this row's review panel; the button is passed so focus can return to it on close.
  onOpen: (threadId: string, button: HTMLButtonElement) => void;
};

/**
 * One pending mapping as a compact row: the rule (cut to one line), the top suggestion with
 * its verdict, a badge when the verifier says no candidate fits, a marker when the verifier
 * failed, and how long it has waited.
 *
 * The whole row is one real button, so the keyboard (Tab, Enter, Space) opens it like a
 * click. Its accessible name is its own text, starting with the full rule (the cut is only
 * visual), plus a hidden "Top suggestion:" so the name says what the topic is.
 * The `{" "}` between parts adds spaces to that name; inside a flex box they take no room.
 */
export function QueueRow({ item, now, open, onOpen }: Props) {
  const proposal = item.proposal;
  const top = proposal.candidates[0] ?? null;
  return (
    <li className={styles.item}>
      <button
        type="button"
        className={open ? `${styles.row} ${styles.rowOpen}` : styles.row}
        aria-haspopup="dialog"
        onClick={(event) => onOpen(item.thread_id, event.currentTarget)}
      >
        <span className={styles.rule}>{proposal.query}</span>{" "}
        <span className={styles.meta}>
          <span className={styles.suggestion}>
            {top === null ? (
              "no suggestion"
            ) : (
              <>
                <span className="visually-hidden">Top suggestion:</span> {top.name}
              </>
            )}
          </span>{" "}
          {top !== null && <VerdictBadge verdict={top.verdict} />}{" "}
          {/* The verifier's "none of these fits" answer, in words, so it reads without colour. */}
          {proposal.none_fit === true && (
            <span className={`${styles.pill} ${styles.noneFit}`}>verifier: no candidate fits</span>
          )}{" "}
          {proposal.verifier === null && (
            <span className={`${styles.pill} ${styles.verifierError}`}>verifier error</span>
          )}{" "}
          <time
            className={styles.age}
            dateTime={item.created_at}
            title={exactTimeLabel(item.created_at)}
          >
            {now === null ? "" : ageLabel(item.created_at, now)}
          </time>
        </span>
      </button>
    </li>
  );
}
