import styles from "./MapEmptyState.module.css";

/**
 * What the results area says before the first mapping: what will come back and that a
 * human decides. Every mapping waits in the review queue (auto-accept is off), so it says
 * "nothing is decided" rather than "nothing is saved".
 */
export function MapEmptyState() {
  return (
    <div className={styles.empty}>
      <p className={styles.title}>No mapping yet</p>
      <p className={styles.text}>
        You&rsquo;ll get up to 10 OpenCRE topics, each judged by an LLM. Nothing is decided
        until a reviewer accepts, rejects or corrects the mapping.
      </p>
    </div>
  );
}
