// One row of the review queue: what it shows, and that the keyboard alone can open it.
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { ReviewQueue } from "../components/ReviewQueue";
import type { PendingReview } from "../lib/api-types";
import { installFakeFetch } from "./fake-fetch";
import { judgedProposal, noneFitProposal, pendingReview, unjudgedProposal } from "./fixtures";

// The fixtures' mappings were created at 12:00 UTC; the tests' clock says 14:00 UTC.
const NOW = "2026-12-03T14:00:00Z";
const LONG_RULE =
  "All administrator logins to production systems need a one-time password from an " +
  "approved authenticator app, and the second factor is checked again after an hour idle";

/** Show the queue with these mappings waiting and return its rows once they are there. */
async function showRows(items: PendingReview[]) {
  installFakeFetch({ "GET /api/review": { status: 200, body: items } });
  render(<ReviewQueue />);
  const list = await screen.findByRole("list", { name: "Mappings waiting for review" });
  return within(list).getAllByRole("listitem");
}

describe("QueueRow", () => {
  beforeEach(() => {
    // Only the clock is faked; timers stay real, so Testing Library's waiting still works.
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(new Date(NOW));
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  test("shows the rule, the top suggestion with its verdict, and the age", async () => {
    const [row] = await showRows([
      pendingReview("thread-1", { ...judgedProposal(), query: LONG_RULE }),
    ]);

    // The rule is cut to one line by CSS only: the full text is still in the row, and the
    // row's accessible name starts with it.
    const button = within(row).getByRole("button");
    expect(button.textContent).toContain(LONG_RULE);
    expect(button.getAttribute("aria-haspopup")).toBe("dialog");
    expect(
      within(row).getByRole("button", {
        name: `${LONG_RULE} Top suggestion: MFA match 2 h ago`,
      }),
    ).toBe(button);
    // The age in words, the exact time in the <time> element.
    const time = row.querySelector("time");
    expect(time?.textContent).toBe("2 h ago");
    expect(time?.getAttribute("dateTime")).toBe("2026-12-03T12:00:00Z");
    expect(time?.getAttribute("title")).toBeTruthy();
  });

  test("an unjudged proposal shows its first candidate as not judged, and the verifier error", async () => {
    const [row] = await showRows([pendingReview("thread-1", unjudgedProposal())]);

    const name = within(row).getByRole("button").textContent ?? "";
    expect(name).toContain("Sessions");
    expect(name).toContain("not judged");
    expect(name).toContain("verifier error");
  });

  test("the no-candidate-fits badge is written out in words", async () => {
    const [row] = await showRows([pendingReview("thread-1", noneFitProposal())]);

    expect(within(row).getByText("verifier: no candidate fits")).toBeTruthy();
    expect(row.textContent).toContain("Sessions");
    expect(row.textContent).toContain("related");
  });

  test("a proposal without candidates says 'no suggestion' and shows no verdict", async () => {
    const [row] = await showRows([
      pendingReview("thread-1", { ...judgedProposal(), candidates: [], none_fit: null }),
    ]);

    expect(row.textContent).toContain("no suggestion");
    expect(row.textContent).not.toContain("match");
    expect(row.textContent).not.toContain("not judged");
  });

  test("Tab reaches the row and Enter or Space opens its review panel", async () => {
    await showRows([pendingReview("thread-1")]);
    const user = userEvent.setup();

    await user.tab(); // Refresh the queue
    await user.tab(); // the row
    const row = screen.getByRole("button", { name: /^All admin logins need an OTP/ });
    expect(document.activeElement).toBe(row);

    await user.keyboard("{Enter}");
    expect(screen.getByRole("dialog", { name: "Review mapping" })).toBeTruthy();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();

    await user.keyboard(" ");
    expect(screen.getByRole("dialog", { name: "Review mapping" })).toBeTruthy();
  });
});
