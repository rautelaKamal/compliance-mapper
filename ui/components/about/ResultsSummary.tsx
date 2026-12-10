import type { FinalResults, Headline } from "../../lib/final-results";
import styles from "./ResultsSummary.module.css";

type Props = {
  results: FinalResults;
  testResultsUrl: string;
};

/** The big number's recall: 3 decimals, e.g. 0.26843 -> "0.268" (owner's choice). */
export function formatRecall(value: number): string {
  return value.toFixed(3);
}

/**
 * The step table's recall: 4 decimals, e.g. 0.33349 -> "0.3335", the same rounding as the
 * README and docs/TEST-RESULTS.md, so the table matches them digit for digit.
 */
export function formatRecallExact(value: number): string {
  return value.toFixed(4);
}

// The three steps scored on TEST, in the order they were built, with what each one is.
const ROWS: { key: "baseline" | "step1b" | "step6b"; step: string; what: string }[] = [
  { key: "baseline", step: "baseline", what: "Embedding search with the base bge-m3" },
  {
    key: "step1b",
    step: "step 1b",
    what: "Adds Postgres full-text search on the title, fused with RRF",
  },
  {
    key: "step6b",
    step: "step 6b (final)",
    what: "Step 1b with the fine-tuned bge-m3, then the LLM verifier",
  },
];

/**
 * The final TEST result: the one big number (baseline -> final recall@5), what it was
 * measured on, what recall@5 means, the three scored steps, and where the confidence
 * intervals are. Every number comes from the `results` prop, which the page reads from
 * the committed result files; nothing here is typed by hand.
 */
export function ResultsSummary({ results, testResultsUrl }: Props) {
  return (
    <>
      <figure className={styles.figure}>
        <p className={styles.headline}>
          <span className={styles.side}>
            <span className={`${styles.value} ${styles.before}`}>
              {formatRecall(results.baseline.recall)}
            </span>{" "}
            <span className={styles.sideLabel}>baseline</span>
          </span>{" "}
          <span className={`${styles.value} ${styles.arrow}`} aria-hidden="true">
            →
          </span>
          <span className="visually-hidden"> to </span>
          <span className={styles.side}>
            <span className={styles.value}>{formatRecall(results.step6b.recall)}</span>{" "}
            <span className={styles.sideLabel}>final (step 6b)</span>
          </span>
        </p>
        <figcaption className={styles.caption}>
          recall@5 on the held-out TEST set, combined NIST 800-53 + ISO 27001 + CWE (n ={" "}
          {results.nCases} cases), scored once
        </figcaption>
      </figure>

      <HeadlineLine headline={results.headline} />

      <p className={`muted ${styles.definition}`}>
        recall@5 is the share of a rule&rsquo;s expert-linked topics found in the top 5
        suggestions, averaged over all cases.
      </p>

      <table className={styles.table}>
        <caption className={styles.tableCaption}>recall@5 per step, combined TEST</caption>
        <thead>
          <tr>
            <th scope="col">Step</th>
            <th scope="col">What it is</th>
            <th scope="col" className={styles.number}>
              recall@5
            </th>
          </tr>
        </thead>
        <tbody>
          {ROWS.map((row) => (
            <tr key={row.key} className={row.key === "step6b" ? styles.final : undefined}>
              <th scope="row">{row.step}</th>
              <td>{row.what}</td>
              <td className={styles.number}>{formatRecallExact(results[row.key].recall)}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <p className={styles.more}>
        <a href={testResultsUrl} rel="noopener noreferrer">
          Confidence intervals and every metric (docs/TEST-RESULTS.md)
        </a>
      </p>
    </>
  );
}

/**
 * The project's headline (docs/EVAL-RULES.md section 5): step 6b's recall@5 on the NIST
 * 800-53 TEST half with its confidence interval, written as the README writes it (4 decimals,
 * the interval with 3). The big number above is the combined set, reported next to it.
 */
export function HeadlineLine({ headline }: { headline: Headline }) {
  const level = Math.round(headline.ciLevel * 100);
  return (
    <p className={styles.headlineLine}>
      <strong>Headline (EVAL-RULES section 5):</strong> recall@5 on the NIST 800-53 TEST half,
      step 6b = {headline.recall.toFixed(4)} [{headline.ciLow.toFixed(3)},{" "}
      {headline.ciHigh.toFixed(3)}] (n = {headline.nCases}, {level}% bootstrap CI).
    </p>
  );
}
