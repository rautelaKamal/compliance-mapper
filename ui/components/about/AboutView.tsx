import type { FinalResults } from "../../lib/final-results";
import { AboutLinks, type AboutLink } from "./AboutLinks";
import styles from "./AboutView.module.css";
import { AutoAcceptNote } from "./AutoAcceptNote";
import { PipelineDiagram } from "./PipelineDiagram";
import { ResultsSummary } from "./ResultsSummary";

type Props = {
  results: FinalResults;
};

const REPO = "https://github.com/rautelaKamal/compliance-mapper";
const TEST_RESULTS_URL = `${REPO}/blob/main/docs/TEST-RESULTS.md`;

// The documents behind this page, in the order a reader would want them.
const LINKS: AboutLink[] = [
  { href: REPO, label: "compliance-mapper on GitHub", detail: "The source code." },
  {
    href: `${REPO}#readme`,
    label: "README",
    detail: "What the project does, the pipeline, how to run it and the final results.",
  },
  {
    href: TEST_RESULTS_URL,
    label: "Final TEST results (docs/TEST-RESULTS.md)",
    detail: "Every metric per standard, with confidence intervals and paired differences.",
  },
  {
    href: `${REPO}/blob/main/docs/EVAL-RULES.md`,
    label: "Evaluation rules (docs/EVAL-RULES.md)",
    detail: "How DEV and TEST are used, and what counts as an improvement.",
  },
  {
    href: `${REPO}/blob/main/docs/ABLATION.md`,
    label: "Ablation: every step on DEV (docs/ABLATION.md)",
    detail: "Each step tried, measured on DEV, and whether it was kept.",
  },
];

/**
 * The About page's content: the problem in one sentence, the pipeline as a diagram, the
 * final TEST result, the auto-accept status and links to the documents. It only shows the
 * data it is given (read by app/about/page.tsx from the committed result files), so tests
 * can render it with made-up numbers.
 */
export function AboutView({ results }: Props) {
  return (
    <div className={styles.page}>
      <header className="page-header">
        <h1>About compliance-mapper</h1>
        <p className="page-lead">
          Mapping one security rule, such as &ldquo;All admin logins need an OTP&rdquo;, to the
          right sections of NIST 800-53, ISO 27001, ASVS and other standards is slow expert work:
          compliance-mapper suggests the matching{" "}
          <a href="https://opencre.org" rel="noopener noreferrer">
            OWASP OpenCRE
          </a>{" "}
          topics, which link those standards, and a human reviews every suggestion.
        </p>
      </header>

      <section aria-labelledby="about-pipeline" className={styles.section}>
        <h2 id="about-pipeline" className={styles.sectionTitle}>
          How it works
        </h2>
        <PipelineDiagram autoAcceptOff={results.autoAccept.chosenThreshold === null} />
      </section>

      <section aria-labelledby="about-results" className={styles.section}>
        <h2 id="about-results" className={styles.sectionTitle}>
          Final TEST results
        </h2>
        <ResultsSummary results={results} testResultsUrl={TEST_RESULTS_URL} />
        <AutoAcceptNote autoAccept={results.autoAccept} />
      </section>

      <section aria-labelledby="about-links" className={styles.section}>
        <h2 id="about-links" className={styles.sectionTitle}>
          Read more
        </h2>
        <AboutLinks links={LINKS} />
      </section>
    </div>
  );
}
