// The review side panel: what it shows, where keyboard focus goes, and how it closes.
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { ReviewQueue } from "../components/ReviewQueue";
import { installFakeFetch } from "./fake-fetch";
import { QUERY, pendingReview, savedDecision } from "./fixtures";

// The fixtures' mappings were created at 12:00 UTC; the tests' clock says 14:00 UTC.
const NOW = "2026-12-03T14:00:00Z";

/** Show a queue of one mapping, open its panel, and return the row button that opened it. */
async function openPanel() {
  installFakeFetch({
    "GET /api/review": { status: 200, body: [pendingReview("thread-1")] },
    "POST /api/review/thread-1": {
      status: 200,
      body: savedDecision({ action: "reject", cre_ids: [] }),
    },
  });
  const user = userEvent.setup();
  render(<ReviewQueue />);
  const row = await screen.findByRole("button", { name: new RegExp(`^${QUERY}`) });
  await user.click(row);
  return { user, row };
}

describe("ReviewPanel", () => {
  beforeEach(() => {
    // Only the clock is faked; timers stay real, so Testing Library's waiting still works.
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(new Date(NOW));
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  test("is a modal dialog named by its heading, which takes focus on open", async () => {
    await openPanel();

    const panel = screen.getByRole("dialog", { name: "Review mapping", description: QUERY });
    expect(panel.getAttribute("aria-modal")).toBe("true");
    expect(document.activeElement).toBe(
      within(panel).getByRole("heading", { name: "Review mapping" }),
    );
  });

  test("shows the full rule, the age and exact time, the proposal and the review form", async () => {
    await openPanel();

    const panel = screen.getByRole("dialog", { name: "Review mapping" });
    expect(panel.textContent).toContain(QUERY);
    expect(panel.textContent).toContain("(2 h ago)");
    expect(panel.querySelector('time[datetime="2026-12-03T12:00:00Z"]')).not.toBeNull();
    expect(within(panel).getByText("Unreviewed suggestions")).toBeTruthy();
    expect(within(panel).getByLabelText("Reviewer name (required)")).toBeTruthy();
  });

  test("says 'Waiting since' once, and the form still names the mapping", async () => {
    await openPanel();

    const panel = screen.getByRole("dialog", { name: "Review mapping" });
    expect(panel.textContent?.match(/waiting since/gi)).toHaveLength(1);
    expect(panel.querySelectorAll("time")).toHaveLength(1);
    const form = within(panel).getByRole("form", { name: "Review this mapping" });
    expect(within(form).getByText("thread-1").closest("p")?.textContent).toBe("Mapping thread-1.");
  });

  test("makes the page behind it inert while it is open", async () => {
    const { user } = await openPanel();

    const list = screen.getByRole("list", { name: "Mappings waiting for review" });
    expect(list.closest("[inert]")).not.toBeNull();
    await user.click(screen.getByRole("button", { name: "Close review panel" }));
    expect(list.closest("[inert]")).toBeNull();
  });

  test("also makes the rest of the frame (top bar, footer) inert, and only while open", async () => {
    // Stand-ins for the layout's top bar and footer, which sit outside the queue.
    const header = document.body.appendChild(document.createElement("header"));
    const footer = document.body.appendChild(document.createElement("footer"));
    try {
      const { user } = await openPanel();
      expect(header.hasAttribute("inert")).toBe(true);
      expect(footer.hasAttribute("inert")).toBe(true);
      const panel = screen.getByRole("dialog", { name: "Review mapping" });
      expect(panel.closest("[inert]")).toBeNull();

      await user.click(screen.getByRole("button", { name: "Close review panel" }));
      expect(header.hasAttribute("inert")).toBe(false);
      expect(footer.hasAttribute("inert")).toBe(false);
    } finally {
      header.remove();
      footer.remove();
    }
  });

  test("Esc closes it and puts focus back on the row", async () => {
    const { user, row } = await openPanel();

    await user.keyboard("{Escape}");

    expect(screen.queryByRole("dialog")).toBeNull();
    expect(document.activeElement).toBe(row);
  });

  test("Esc also closes it while typing in the form", async () => {
    const { user, row } = await openPanel();

    await user.type(screen.getByLabelText("Reviewer name (required)"), "rev");
    await user.keyboard("{Escape}");

    expect(screen.queryByRole("dialog")).toBeNull();
    expect(document.activeElement).toBe(row);
  });

  test("the Close button closes it and puts focus back on the row", async () => {
    const { user, row } = await openPanel();

    await user.click(screen.getByRole("button", { name: "Close review panel" }));

    expect(screen.queryByRole("dialog")).toBeNull();
    expect(document.activeElement).toBe(row);
  });

  test("Tab and Shift+Tab stay inside the panel", async () => {
    const { user } = await openPanel();
    const panel = screen.getByRole("dialog", { name: "Review mapping" });
    const close = within(panel).getByRole("button", { name: "Close review panel" });

    // From the heading, Shift+Tab wraps round to the panel's last control...
    await user.tab({ shift: true });
    expect(panel.contains(document.activeElement)).toBe(true);
    expect(document.activeElement).not.toBe(close);
    // ...and Tab from that last control comes back to the first one, Close.
    await user.tab();
    expect(document.activeElement).toBe(close);
    // Shift+Tab from the first control goes to the last again, not to the page behind.
    await user.tab({ shift: true });
    expect(panel.contains(document.activeElement)).toBe(true);
    expect(document.activeElement).not.toBe(close);
  });

  test("after a decision the panel closes and focus goes to the saved decision", async () => {
    const { user } = await openPanel();
    const panel = screen.getByRole("dialog", { name: "Review mapping" });

    await user.type(within(panel).getByLabelText("Reviewer name (required)"), "rev-1");
    await user.click(within(panel).getByLabelText(/^Reject/));
    await user.click(within(panel).getByRole("button", { name: "Save decision" }));

    const heading = await screen.findByRole("heading", { name: "Decision saved" });
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(document.activeElement).toBe(heading);
  });
});
