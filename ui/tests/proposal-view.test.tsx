import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { ProposalView } from "../components/ProposalView";
import { installFakeFetch, sentRequests } from "./fake-fetch";
import { judgedProposal, noneFitProposal, topicDetail, unjudgedProposal } from "./fixtures";

/** The table's body rows as lists of cell texts. */
function rowTexts(): string[][] {
  const table = screen.getByRole("table", { name: /Candidates in final order/ });
  const rows = within(table).getAllByRole("row").slice(1); // skip the header row
  return rows.map((row) =>
    within(row)
      .getAllByRole("cell")
      .map((cell) => cell.textContent ?? ""),
  );
}

describe("ProposalView", () => {
  test("shows the candidates in final order with verdict, confidence and retriever rank", () => {
    render(<ProposalView proposal={judgedProposal()} />);

    const rows = rowTexts();
    expect(rows.map((cells) => cells.slice(0, 6))).toEqual([
      ["1", "MFA", "111-111", "match", "0.90", "2"],
      ["2", "Sessions", "222-222", "related", "0.40", "1"],
      ["3", "Logging", "333-333", "no match", "0.05", "3"],
    ]);
    expect(screen.getByText("fake/verifier")).toBeTruthy();
    expect(screen.getByText(/The candidates are in\s+its final order/)).toBeTruthy();
  });

  test("says plainly that the mapping is an unreviewed suggestion and auto-accept is off", () => {
    render(<ProposalView proposal={judgedProposal()} />);

    expect(screen.getByText("Unreviewed suggestions")).toBeTruthy();
    expect(screen.getByText(/Auto-accept is off, so every mapping waits for a human/)).toBeTruthy();
    expect(screen.getByText(/they are suggestions too, not\s+answers/)).toBeTruthy();
  });

  test("without a verifier, shows its error and the search order without verdicts", () => {
    render(<ProposalView proposal={unjudgedProposal()} />);

    expect(screen.getByText("No verifier verdicts")).toBeTruthy();
    expect(screen.getByText("Verifier error: groq: RateLimitError (HTTP 429)")).toBeTruthy();
    expect(screen.getByText(/search \(retriever\) order, without verdicts/)).toBeTruthy();
    expect(rowTexts().map((cells) => cells.slice(0, 6))).toEqual([
      ["1", "Sessions", "222-222", "not judged", "none", "1"],
      ["2", "MFA", "111-111", "not judged", "none", "2"],
    ]);
  });

  test("warns, right after the verifier line, when the verifier says no candidate fits", () => {
    render(<ProposalView proposal={noneFitProposal()} />);

    const title = screen.getByText("Verifier: no candidate fits");
    expect(screen.getByText(/none of these topics fits this control/)).toBeTruthy();
    expect(screen.getByText(/reject or correct the mapping\s+if none of them fits/)).toBeTruthy();
    // The warning box comes straight after the "Verdicts suggested by ..." line.
    const verifierLine = screen.getByText(/Verdicts suggested by the LLM verifier/);
    expect(verifierLine.nextElementSibling).toBe(title.parentElement);
  });

  test("leaves out the advice on what to decide once the decision is saved", () => {
    render(<ProposalView proposal={noneFitProposal()} decided />);

    expect(screen.getByText("Verifier: no candidate fits")).toBeTruthy();
    expect(screen.getByText(/this is a suggestion, not an answer\.$/)).toBeTruthy();
    expect(screen.queryByText(/reject or correct the mapping/)).toBeNull();
  });

  test("shows no 'no candidate fits' warning when none_fit is false", () => {
    render(<ProposalView proposal={judgedProposal()} />);

    expect(screen.queryByText("Verifier: no candidate fits")).toBeNull();
  });

  test("shows no 'no candidate fits' warning when none_fit is null", () => {
    render(<ProposalView proposal={unjudgedProposal()} />);

    expect(screen.queryByText("Verifier: no candidate fits")).toBeNull();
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

    expect(await screen.findByRole("heading", { name: /Multi-factor authentication/ })).toBeTruthy();
    expect(button.getAttribute("aria-expanded")).toBe("true");
    expect(sentRequests(fake)).toEqual(["GET /api/topics/111-111"]);
  });
});
