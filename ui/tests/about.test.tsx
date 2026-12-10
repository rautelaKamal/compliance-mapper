import { render, screen, within } from "@testing-library/react";
import { describe, expect, test } from "vitest";
import { AboutView } from "../components/about/AboutView";
import type { FinalResults } from "../lib/final-results";

// Made-up numbers, so the tests show that the page prints what it is given.
function madeUpResults(chosenThreshold: number | null = null): FinalResults {
  return {
    baseline: { recall: 0.1111, nCases: 99 },
    step1b: { recall: 0.2222, nCases: 99 },
    step6b: { recall: 0.4444, nCases: 99 },
    nCases: 99,
    headline: { recall: 0.3333, ciLow: 0.25, ciHigh: 0.4, ciLevel: 0.95, nCases: 33 },
    autoAccept: { precisionTarget: 0.65, chosenThreshold },
  };
}

const REPO = "https://github.com/rautelaKamal/compliance-mapper";

describe("AboutView", () => {
  test("headings are in order: the page title, then one h2 per section", () => {
    render(<AboutView results={madeUpResults()} />);
    expect(screen.getByRole("heading", { level: 1, name: "About compliance-mapper" })).toBeTruthy();
    const sections = screen.getAllByRole("heading", { level: 2 }).map((h) => h.textContent);
    expect(sections).toEqual(["How it works", "Final TEST results", "Read more"]);
  });

  test("the problem statement links OWASP OpenCRE to opencre.org", () => {
    render(<AboutView results={madeUpResults()} />);
    expect(screen.getByText(/is slow expert work: compliance-mapper suggests the matching/)).toBeTruthy();
    const link = screen.getByRole("link", { name: "OWASP OpenCRE" });
    expect(link.getAttribute("href")).toBe("https://opencre.org");
    expect(link.getAttribute("rel")).toBe("noopener noreferrer");
  });

  test("the pipeline is an ordered list of four steps with hidden arrows between them", () => {
    render(<AboutView results={madeUpResults()} />);
    const section = screen.getByRole("region", { name: "How it works" });
    const steps = within(within(section).getByRole("list")).getAllByRole("listitem");
    expect(steps.map((step) => within(step).getByRole("heading", { level: 3 }).textContent)).toEqual([
      "Search",
      "Fine-tuned retrieval",
      "LLM verifier",
      "Human review",
    ]);
    expect(within(section).getByText(/the top 10 topics go on/)).toBeTruthy();
    const arrows = within(section).getAllByText("→");
    expect(arrows).toHaveLength(3);
    arrows.forEach((arrow) => expect(arrow.getAttribute("aria-hidden")).toBe("true"));
  });

  test("the big number shows the baseline and final recall@5 it is given, with its label", () => {
    render(<AboutView results={madeUpResults()} />);
    const figure = screen.getByRole("figure");
    expect(within(figure).getByText("0.111")).toBeTruthy();
    expect(within(figure).getByText("0.444")).toBeTruthy();
    expect(within(figure).getByText("→").getAttribute("aria-hidden")).toBe("true");
    expect(figure.textContent).toContain(
      "recall@5 on the held-out TEST set, combined NIST 800-53 + ISO 27001 + CWE (n = 99 cases), scored once",
    );
    expect(
      screen.getByText(/share of a rule.s expert-linked topics found in the top 5 suggestions/),
    ).toBeTruthy();
  });

  test("the NIST headline is written out with its CI, as the README writes it", () => {
    render(<AboutView results={madeUpResults()} />);
    const line = screen.getByText(/Headline \(EVAL-RULES section 5\):/).closest("p");
    expect(line?.textContent).toBe(
      "Headline (EVAL-RULES section 5): recall@5 on the NIST 800-53 TEST half, step 6b = " +
        "0.3333 [0.250, 0.400] (n = 33, 95% bootstrap CI).",
    );
  });

  test("the step table lists baseline, step 1b and step 6b with 4 decimals, as the README", () => {
    render(<AboutView results={madeUpResults()} />);
    const table = screen.getByRole("table", { name: "recall@5 per step, combined TEST" });
    const rows = within(table).getAllByRole("row").slice(1);
    const cells = rows.map((row) => [
      within(row).getByRole("rowheader").textContent,
      within(row).getAllByRole("cell").at(-1)?.textContent,
    ]);
    expect(cells).toEqual([
      ["baseline", "0.1111"],
      ["step 1b", "0.2222"],
      ["step 6b (final)", "0.4444"],
    ]);
  });

  test("auto-accept is 'off' with the given precision target when no threshold was chosen", () => {
    render(<AboutView results={madeUpResults(null)} />);
    expect(
      screen.getByText(
        "Auto-accept is off: on DEV, no confidence threshold made precision reliably reach 0.65 (the lower end of its 95% confidence interval stayed below it), so every mapping goes to a human reviewer.",
      ),
    ).toBeTruthy();
    expect(screen.getByText(/auto-accept is off\.$/)).toBeTruthy(); // the Human review step
  });

  test("a chosen threshold is shown instead, and 'off' appears nowhere", () => {
    render(<AboutView results={madeUpResults(0.8)} />);
    expect(screen.queryAllByText(/auto-accept is off/i)).toHaveLength(0);
    expect(
      screen.getByText(
        "Auto-accept threshold chosen on DEV: 0.80, for the precision target of 0.65.",
      ),
    ).toBeTruthy();
  });

  test("links to the repo, the README and the docs, each leaving the site safely", () => {
    render(<AboutView results={madeUpResults()} />);
    const expected: [RegExp, string][] = [
      [/^compliance-mapper on GitHub$/, REPO],
      [/^README$/, `${REPO}#readme`],
      [/^Final TEST results/, `${REPO}/blob/main/docs/TEST-RESULTS.md`],
      [/^Confidence intervals and every metric/, `${REPO}/blob/main/docs/TEST-RESULTS.md`],
      [/^Evaluation rules/, `${REPO}/blob/main/docs/EVAL-RULES.md`],
      [/^Ablation: every step on DEV/, `${REPO}/blob/main/docs/ABLATION.md`],
    ];
    for (const [name, href] of expected) {
      const link = screen.getByRole("link", { name });
      expect(link.getAttribute("href")).toBe(href);
      expect(link.getAttribute("rel")).toBe("noopener noreferrer");
    }
  });
});
