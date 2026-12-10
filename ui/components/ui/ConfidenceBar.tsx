import styles from "./ConfidenceBar.module.css";

type Props = {
  confidence: number | null;
};

/** A confidence (0..1) as a whole percentage, e.g. 0.85 -> "85%"; null -> "no confidence". */
export function confidencePercent(confidence: number | null): string {
  if (confidence === null) {
    return "no confidence";
  }
  const clamped = Math.min(1, Math.max(0, confidence));
  return `${Math.round(clamped * 100)}%`;
}

/**
 * The confidence as text, e.g. "90%", followed by a hidden " confidence" that only screen
 * readers read, so they say "90% confidence" and the number cannot be taken for a match
 * score. null stays "no confidence", which already says what it is.
 */
export function ConfidenceText({ confidence }: Props) {
  const text = confidencePercent(confidence);
  if (confidence === null) {
    return <>{text}</>;
  }
  return (
    <>
      {text}
      <span className="visually-hidden"> confidence</span>
    </>
  );
}

/**
 * The verifier's confidence as a thin neutral bar with the percentage written next to it.
 * The bar is grey, not coloured: colour means status in this UI, and confidence is not a
 * status. The percentage is the real information; the bar is only a visual aid, so it is
 * hidden from screen readers and the text says it all. Callers show it only for "match"
 * and "related" (showsConfidence in ./confidence.ts).
 */
export function ConfidenceBar({ confidence }: Props) {
  const width = confidence === null ? 0 : Math.min(1, Math.max(0, confidence)) * 100;
  return (
    <span className={styles.wrap}>
      <span className={styles.track} aria-hidden="true">
        <span className={styles.fill} style={{ width: `${width}%` }} />
      </span>
      <span className={styles.value}>
        <ConfidenceText confidence={confidence} />
      </span>
    </span>
  );
}
