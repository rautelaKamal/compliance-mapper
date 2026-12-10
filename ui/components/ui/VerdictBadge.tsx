import type { Verdict } from "../../lib/api-types";
import { verdictLabel } from "../../lib/format";
import styles from "./VerdictBadge.module.css";

type Props = {
  verdict: Verdict | null;
};

// The colour of each verdict (app/tokens.css): green, amber, grey; "not judged" is grey too.
const TONE: Record<Verdict | "none", string> = {
  match: styles.match,
  related: styles.related,
  no_match: styles.noMatch,
  none: styles.noMatch,
};

/**
 * The LLM verifier's verdict as a small badge. The word is always written out (match,
 * related, no match, not judged), so the badge reads the same in greyscale; the colour
 * only repeats it.
 */
export function VerdictBadge({ verdict }: Props) {
  const tone = TONE[verdict ?? "none"];
  return <span className={`${styles.badge} ${tone}`}>{verdictLabel(verdict)}</span>;
}
