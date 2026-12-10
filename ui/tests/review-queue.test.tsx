import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import { ReviewQueue } from "../components/ReviewQueue";
import type { MappingProposal, PendingReview } from "../lib/api-types";
import { installFakeFetch, sentRequests } from "./fake-fetch";
import {
  judgedProposal,
  noneFitProposal,
  pendingReview,
  savedDecision,
  unjudgedProposal,
} from "./fixtures";

const EMPTY_TEXT = "Nothing to review. Map a control to add one";

/** A made-up pending mapping with its own rule text, so each row has its own name. */
function waitingWithRule(
  threadId: string,
  rule: string,
  proposal: MappingProposal = judgedProposal(),
): PendingReview {
  return pendingReview(threadId, { ...proposal, query: rule });
}

describe("ReviewQueue", () => {
  test("lists the pending mappings in the API's order (oldest first)", async () => {
    const older = pendingReview("thread-1");
    const newer = { ...pendingReview("thread-2", unjudgedProposal()), created_at: "2026-12-03T13:00:00Z" };
    installFakeFetch({ "GET /api/review": { status: 200, body: [older, newer] } });
    render(<ReviewQueue />);

    const list = await screen.findByRole("list", { name: "Mappings waiting for review" });
    const items = within(list).getAllByRole("listitem");
    expect(items).toHaveLength(2);
    // The row shows the age; the exact time is in the <time> element's dateTime.
    expect(items[0].querySelector("time")?.getAttribute("dateTime")).toBe("2026-12-03T12:00:00Z");
    expect(items[1].querySelector("time")?.getAttribute("dateTime")).toBe("2026-12-03T13:00:00Z");
    // Judged: the verifier's top suggestion; unjudged: the "verifier error" marker.
    expect(items[0].textContent).toContain("MFA");
    expect(items[0].textContent).not.toContain("verifier error");
    expect(items[1].textContent).toContain("verifier error");
  });

  test("badges an item whose verifier says no candidate fits, and only that one", async () => {
    installFakeFetch({
      "GET /api/review": {
        status: 200,
        body: [
          pendingReview("thread-1", noneFitProposal()), // none_fit: true
          pendingReview("thread-2", judgedProposal()), // none_fit: false
          pendingReview("thread-3", unjudgedProposal()), // none_fit: null
        ],
      },
    });
    render(<ReviewQueue />);

    const list = await screen.findByRole("list", { name: "Mappings waiting for review" });
    const items = within(list).getAllByRole("listitem");
    expect(items[0].textContent).toContain("verifier: no candidate fits");
    expect(items[1].textContent).not.toContain("no candidate fits");
    expect(items[2].textContent).not.toContain("no candidate fits");
  });

  test("says so when nothing is waiting, with a link to map a control", async () => {
    installFakeFetch({ "GET /api/review": { status: 200, body: [] } });
    render(<ReviewQueue />);

    expect(await screen.findByText(EMPTY_TEXT)).toBeTruthy();
    const link = screen.getByRole("link", { name: "Map a control" });
    expect(link.getAttribute("href")).toBe("/");
    expect(screen.queryByRole("list", { name: "Mappings waiting for review" })).toBeNull();
    expect(screen.getByRole("status").textContent).toBe("0 mappings waiting");
  });

  test("says it is loading until the queue arrives, then how many are waiting", async () => {
    installFakeFetch({
      "GET /api/review": { status: 200, body: [pendingReview("thread-1")] },
    });
    render(<ReviewQueue />);

    expect(screen.getByRole("status").textContent).toBe("Loading the review queue…");
    await screen.findByRole("list", { name: "Mappings waiting for review" });
    expect(screen.getByRole("status").textContent).toBe("1 mapping waiting");
  });

  test("shows an API error instead of the list", async () => {
    installFakeFetch({ "GET /api/review": { status: 500, body: { detail: "internal server error" } } });
    render(<ReviewQueue />);

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("Server error (500)");
    expect(alert.textContent).toContain("internal server error");
  });

  test("opens one mapping, saves a decision, and removes it from the list", async () => {
    const fake = installFakeFetch({
      "GET /api/review": { status: 200, body: [pendingReview("thread-1")] },
      "POST /api/review/thread-1": {
        status: 200,
        body: savedDecision({ action: "reject", cre_ids: [] }),
      },
    });
    const user = userEvent.setup();
    render(<ReviewQueue />);

    await user.click(await screen.findByRole("button", { name: /^All admin logins need an OTP/ }));
    const panel = screen.getByRole("dialog", { name: "Review mapping" });
    expect(within(panel).getByText("Unreviewed suggestions")).toBeTruthy();
    await user.type(within(panel).getByLabelText("Reviewer name (required)"), "rev-1");
    await user.click(within(panel).getByLabelText(/^Reject/));
    await user.click(within(panel).getByRole("button", { name: "Save decision" }));

    expect(await screen.findByRole("heading", { name: "Decision saved" })).toBeTruthy();
    expect(screen.getByText(EMPTY_TEXT)).toBeTruthy();
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(sentRequests(fake)).toEqual(["GET /api/review", "POST /api/review/thread-1"]);
  });

  test("Refresh loads the queue again", async () => {
    const fake = installFakeFetch({ "GET /api/review": { status: 200, body: [] } });
    const user = userEvent.setup();
    render(<ReviewQueue />);

    await screen.findByText(EMPTY_TEXT);
    await user.click(screen.getByRole("button", { name: "Refresh the queue" }));

    expect(sentRequests(fake)).toEqual(["GET /api/review", "GET /api/review"]);
    await waitFor(() => expect(screen.getByRole("status").textContent).toBe("0 mappings waiting"));
  });

  test("a save that finishes after another one does not undo it or close its panel", async () => {
    // thread-1's save is held until the test releases it; everything else answers at once.
    let releaseFirst = () => {};
    const firstHeld = new Promise<void>((resolve) => {
      releaseFirst = resolve;
    });
    const json = (body: unknown) =>
      new Response(JSON.stringify(body), { headers: { "content-type": "application/json" } });
    const replies: Record<string, () => Promise<Response>> = {
      "GET /api/review": async () =>
        json([
          waitingWithRule("thread-1", "Rule one"),
          waitingWithRule("thread-2", "Rule two"),
          waitingWithRule("thread-3", "Rule three"),
        ]),
      "POST /api/review/thread-1": async () => {
        await firstHeld;
        return json(savedDecision({ thread_id: "thread-1", action: "reject", cre_ids: [] }));
      },
      "POST /api/review/thread-2": async () =>
        json(savedDecision({ thread_id: "thread-2", action: "reject", cre_ids: [] })),
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const reply = replies[`${init?.method ?? "GET"} ${String(input)}`];
        if (reply === undefined) {
          throw new Error(`unexpected request in a test: ${String(input)}`);
        }
        return reply();
      }),
    );
    const user = userEvent.setup();
    render(<ReviewQueue />);

    /** Open one mapping and send a "reject" decision for it. */
    async function reject(rule: string) {
      await user.click(await screen.findByRole("button", { name: new RegExp(`^${rule} `) }));
      const panel = screen.getByRole("dialog", { name: "Review mapping" });
      await user.type(within(panel).getByLabelText("Reviewer name (required)"), "rev-1");
      await user.click(within(panel).getByLabelText(/^Reject/));
      await user.click(within(panel).getByRole("button", { name: "Save decision" }));
    }

    await reject("Rule one"); // held
    await user.click(screen.getByRole("button", { name: "Close review panel" }));
    await reject("Rule two"); // saved at once
    await screen.findByRole("heading", { name: "Decision saved" });
    await user.click(screen.getByRole("button", { name: /^Rule three / }));
    releaseFirst();

    await waitFor(() =>
      expect(screen.getAllByRole("heading", { name: "Decision saved" })).toHaveLength(2),
    );
    const list = screen.getByRole("list", { name: "Mappings waiting for review" });
    expect(within(list).getAllByRole("listitem")).toHaveLength(1);
    // thread-3's panel, opened before thread-1's late answer, is still open (the panel's
    // description is its rule).
    expect(
      screen.getByRole("dialog", { name: "Review mapping", description: "Rule three" }),
    ).toBeTruthy();
  });
});
