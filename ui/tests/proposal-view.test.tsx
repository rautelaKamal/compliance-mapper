import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { ProposalView } from "../components/ProposalView";
import { installFakeFetch, sentRequests } from "./fake-fetch";
import { judgedProposal, noneFitProposal, topicDetail, unjudgedProposal } from "./fixtures";

// The banner's sentence while the mapping waits for a decision (owner's wording).
const NONE_FIT_SENTENCE = "The AI thinks none of these fit; consider searching manually.";

/**
 * The ranked list's rows, each as one line of text: rank, name, id, verdict, confidence
 * (match and related only, with its hidden word "confidence"), search rank and the "Show"
 * button, with spaces collapsed.
 */
function rowTexts(): string[] {
  const list = screen.getByRole("list", { name: /Candidates in final order/ });
  return within(list)
    .getAllByRole("listitem")
    .map((item) => (item.firstElementChild?.textContent ?? "").replace(/\s+/g, " ").trim());
}

describe("ProposalView", () => {
  test("shows the candidates in final order with verdict, confidence and search rank", () => {
    render(<ProposalView proposal={judgedProposal()} />);

    // No percentage next to "no match": it would read as a match score.
    expect(rowTexts()).toEqual([
      "1 MFA 111-111 match 90% confidence search rank 2 Show",
      "2 Sessions 222-222 related 40% confidence search rank 1 Show",
      "3 Logging 333-333 no match search rank 3 Show",
    ]);
    expect(screen.getByRole("list", { name: "Candidates in final order (3)" })).toBeTruthy();
    expect(screen.getByText("fake/verifier")).toBeTruthy();
    expect(screen.getByText(/suggested by the LLM verifier/).textContent).toBe(
      "Verdicts and confidences suggested by the LLM verifier fake/verifier, in its final order.",
    );
  });

  test("says plainly that the mapping is an unreviewed suggestion and auto-accept is off", () => {
    render(<ProposalView proposal={judgedProposal()} />);

    expect(screen.getByText("Unreviewed suggestions")).toBeTruthy();
    expect(screen.getByText(/Auto-accept is off, so every mapping waits for a human/)).toBeTruthy();
    expect(screen.getByText(/^Nothing here is decided/).textContent).toBe(
      "Nothing here is decided until a reviewer accepts, rejects or corrects it. " +
        "Auto-accept is off, so every mapping waits for a human.",
    );
  });

  test("without a verifier, shows its error and the search order without verdicts", () => {
    render(<ProposalView proposal={unjudgedProposal()} />);

    expect(screen.getByText("No verifier verdicts")).toBeTruthy();
    expect(screen.getByText("Verifier error: groq: RateLimitError (HTTP 429)")).toBeTruthy();
    expect(screen.getByText(/search \(retriever\) order, without verdicts/)).toBeTruthy();
    expect(rowTexts()).toEqual([
      "1 Sessions 222-222 not judged search rank 1 Show",
      "2 MFA 111-111 not judged search rank 2 Show",
    ]);
  });

  test("shows the rule as 'Control:' unless showQuery is false (the review panel shows it)", () => {
    const { rerender } = render(<ProposalView proposal={judgedProposal()} />);
    expect(screen.getByText("Control:")).toBeTruthy();
    rerender(<ProposalView proposal={judgedProposal()} showQuery={false} />);
    expect(screen.queryByText("Control:")).toBeNull();
  });

  test("shows the 'no good fit' banner at the top of the results when none_fit is true", () => {
    render(<ProposalView proposal={noneFitProposal()} />);

    const sentence = screen.getByText(NONE_FIT_SENTENCE);
    const banner = sentence.parentElement as HTMLElement;
    // A written label, so the banner reads without its amber colour.
    expect(within(banner).getByText(/No good fit/).textContent).toBe("Warning: No good fit");
    // It comes before the verifier line and the list.
    const verifierLine = screen.getByText(/suggested by the LLM verifier/);
    const list = screen.getByRole("list", { name: /Candidates in final order/ });
    expect(banner.compareDocumentPosition(verifierLine) & Node.DOCUMENT_POSITION_FOLLOWING).toBe(
      Node.DOCUMENT_POSITION_FOLLOWING,
    );
    expect(banner.compareDocumentPosition(list) & Node.DOCUMENT_POSITION_FOLLOWING).toBe(
      Node.DOCUMENT_POSITION_FOLLOWING,
    );
  });

  test("leaves out the advice on what to do once the decision is saved", () => {
    render(<ProposalView proposal={noneFitProposal()} decided />);

    expect(screen.getByText(/No good fit/)).toBeTruthy();
    expect(screen.getByText("The AI thinks none of these fit.")).toBeTruthy();
    expect(screen.queryByText(/consider searching manually/)).toBeNull();
  });

  test("shows no 'no good fit' banner when none_fit is false", () => {
    render(<ProposalView proposal={judgedProposal()} />);

    expect(screen.queryByText(/No good fit/)).toBeNull();
    expect(screen.queryByText(/The AI thinks none of these fit/)).toBeNull();
  });

  test("shows no 'no good fit' banner when none_fit is null", () => {
    render(<ProposalView proposal={unjudgedProposal()} />);

    expect(screen.queryByText(/No good fit/)).toBeNull();
    expect(screen.queryByText(/The AI thinks none of these fit/)).toBeNull();
  });

  test("opens a candidate's linked sections on request", async () => {
    const fake = installFakeFetch({
      "GET /api/topics/111-111": { status: 200, body: topicDetail() },
    });
    const user = userEvent.setup();
    render(<ProposalView proposal={judgedProposal()} />);

    const button = screen.getByRole("button", { name: "Show sections of MFA" });
    expect(button.getAttribute("aria-expanded")).toBe("false");
    await user.click(button);

    expect(
      await screen.findByRole("heading", { name: /linked to this topic by experts \(2\)/ }),
    ).toBeTruthy();
    expect(button.getAttribute("aria-expanded")).toBe("true");
    expect(sentRequests(fake)).toEqual(["GET /api/topics/111-111"]);
  });
});
