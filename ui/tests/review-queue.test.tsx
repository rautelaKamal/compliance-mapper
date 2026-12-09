import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import { ReviewQueue } from "../components/ReviewQueue";
import { installFakeFetch, sentRequests } from "./fake-fetch";
import {
  judgedProposal,
  noneFitProposal,
  pendingReview,
  savedDecision,
  unjudgedProposal,
} from "./fixtures";

describe("ReviewQueue", () => {
  test("lists the pending mappings in the API's order (oldest first)", async () => {
    const older = pendingReview("thread-1");
    const newer = { ...pendingReview("thread-2", unjudgedProposal()), created_at: "2026-12-03T13:00:00Z" };
    installFakeFetch({ "GET /api/review": { status: 200, body: [older, newer] } });
    render(<ReviewQueue />);

    const list = await screen.findByRole("list", { name: "Mappings waiting for review" });
    const items = within(list).getAllByRole("listitem");
    expect(items).toHaveLength(2);
    expect(items[0].textContent).toContain("2026-12-03T12:00:00Z");
    expect(items[0].textContent).toContain("verifier fake/verifier");
    expect(items[1].textContent).toContain("no verifier verdicts");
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
    expect(items[0].textContent).toContain("verifier fake/verifier · verifier: no candidate fits");
    expect(items[1].textContent).not.toContain("no candidate fits");
    expect(items[2].textContent).not.toContain("no candidate fits");
  });

  test("says so when nothing is waiting", async () => {
    installFakeFetch({ "GET /api/review": { status: 200, body: [] } });
    render(<ReviewQueue />);

    expect(await screen.findByText("No mappings are waiting for review.")).toBeTruthy();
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

    await user.click(await screen.findByRole("button", { name: "Review mapping thread-1" }));
    expect(screen.getByText("Unreviewed suggestions")).toBeTruthy();
    await user.type(screen.getByLabelText("Reviewer name (required)"), "rev-1");
    await user.click(screen.getByLabelText(/^Reject/));
    await user.click(screen.getByRole("button", { name: "Save decision" }));

    expect(await screen.findByRole("heading", { name: "Decision saved" })).toBeTruthy();
    expect(screen.getByText("No mappings are waiting for review.")).toBeTruthy();
    expect(sentRequests(fake)).toEqual(["GET /api/review", "POST /api/review/thread-1"]);
  });

  test("Refresh loads the queue again", async () => {
    const fake = installFakeFetch({ "GET /api/review": { status: 200, body: [] } });
    const user = userEvent.setup();
    render(<ReviewQueue />);

    await screen.findByText("No mappings are waiting for review.");
    await user.click(screen.getByRole("button", { name: "Refresh the queue" }));

    expect(sentRequests(fake)).toEqual(["GET /api/review", "GET /api/review"]);
  });

  test("a save that finishes after another one does not undo it or close its form", async () => {
    // thread-1's save is held until the test releases it; everything else answers at once.
    let releaseFirst = () => {};
    const firstHeld = new Promise<void>((resolve) => {
      releaseFirst = resolve;
    });
    const json = (body: unknown) =>
      new Response(JSON.stringify(body), { headers: { "content-type": "application/json" } });
    const replies: Record<string, () => Promise<Response>> = {
      "GET /api/review": async () =>
        json([pendingReview("thread-1"), pendingReview("thread-2"), pendingReview("thread-3")]),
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
    async function reject(threadId: string) {
      await user.click(await screen.findByRole("button", { name: `Review mapping ${threadId}` }));
      await user.type(screen.getByLabelText("Reviewer name (required)"), "rev-1");
      await user.click(screen.getByLabelText(/^Reject/));
      await user.click(screen.getByRole("button", { name: "Save decision" }));
    }

    await reject("thread-1"); // held
    await user.click(screen.getByRole("button", { name: "Close mapping thread-1" }));
    await reject("thread-2"); // saved at once
    await screen.findByRole("heading", { name: "Decision saved" });
    await user.click(screen.getByRole("button", { name: "Review mapping thread-3" }));
    releaseFirst();

    await waitFor(() =>
      expect(screen.getAllByRole("heading", { name: "Decision saved" })).toHaveLength(2),
    );
    const list = screen.getByRole("list", { name: "Mappings waiting for review" });
    expect(within(list).getAllByRole("listitem")).toHaveLength(1);
    // thread-3's form, opened before thread-1's late answer, is still open.
    expect(screen.getByRole("button", { name: "Close mapping thread-3" })).toBeTruthy();
  });
});
