import styles from "./PipelineDiagram.module.css";

type Props = {
  // True when no auto-accept threshold was chosen (chosen_threshold is null in the report).
  autoAcceptOff: boolean;
};

type Step = { title: string; text: string };

/**
 * The four steps of the live service as a simple diagram: an ordered list drawn as boxes
 * joined by arrows, side by side on wide screens and stacked on narrow ones. The arrows
 * are decoration only (hidden from screen readers); the list order already says it all.
 * "auto-accept is off" is said only when the auto-accept report chose no threshold.
 */
export function PipelineDiagram({ autoAcceptOff }: Props) {
  const steps: Step[] = [
    { title: "Search", text: "Your rule, in plain English, is the search query." },
    {
      title: "Fine-tuned retrieval",
      text:
        "bge-m3, fine-tuned on OpenCRE expert links of other standards, plus Postgres " +
        "full-text search, fused into one ranking; the top 10 topics go on.",
    },
    {
      title: "LLM verifier",
      text:
        "Judges each topic as match, related or no match, with a confidence, and may say " +
        "that none fits.",
    },
    {
      title: "Human review",
      text: autoAcceptOff
        ? "A reviewer accepts, rejects or corrects every suggestion; auto-accept is off."
        : "A reviewer accepts, rejects or corrects the suggestions.",
    },
  ];
  return (
    <ol className={styles.steps}>
      {steps.map((step, index) => (
        <li key={step.title} className={styles.step}>
          <div className={styles.card}>
            <h3 className={styles.title}>{step.title}</h3>
            <p className={styles.text}>{step.text}</p>
          </div>
          {index < steps.length - 1 && (
            <span className={styles.arrow} aria-hidden="true">
              →
            </span>
          )}
        </li>
      ))}
    </ol>
  );
}
