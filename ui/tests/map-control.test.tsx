import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { MapControl } from "../components/MapControl";
import { installFakeFetch, sentBody, sentRequests } from "./fake-fetch";
import { QUERY, pendingReview, savedDecision, unjudgedProposal } from "./fixtures";

/** The ranked list of suggested topics. */
function candidateList(): HTMLElement {
  return screen.getByRole("list", { name: /Candidates in final order/ });
}

describe("MapControl", () => {
  test("sends the rule (spaces trimmed) and shows the unreviewed candidates and the review form", async () => {
    const fake = installFakeFetch({
      "POST /api/map": { status: 200, body: { status: "pending_review", pending: pendingReview() } },
    });
    const user = userEvent.setup();
    render(<MapControl />);

    await user.type(screen.getByLabelText(/Security rule/), `  ${QUERY}  `);
    await user.click(screen.getByRole("button", { name: "Map this control" }));

    expect(await screen.findByText("Unreviewed suggestions")).toBeTruthy();
    expect(sentRequests(fake)).toEqual(["POST /api/map"]);
    expect(sentBody(fake, 0)).toEqual({ query: QUERY });
    expect(within(candidateList()).getByText("MFA")).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Review this mapping" })).toBeTruthy();
    expect(screen.getByRole("status").textContent).toBe(
      "Done: 3 suggested topics, waiting for review.",
    );
  });

  test("the review form on the Map page still says since when the mapping has waited", async () => {
    installFakeFetch({
      "POST /api/map": { status: 200, body: { status: "pending_review", pending: pendingReview() } },
    });
    const user = userEvent.setup();
    render(<MapControl />);

    await user.type(screen.getByLabelText(/Security rule/), QUERY);
    await user.click(screen.getByRole("button", { name: "Map this control" }));

    const form = await screen.findByRole("form", { name: "Review this mapping" });
    const line = within(form).getByText(/waiting since/);
    expect(line.textContent).toMatch(/^Mapping thread-1, waiting since .+\.$/);
    expect(line.querySelector('time[datetime="2026-12-03T12:00:00Z"]')).not.toBeNull();
  });

  test("shows the verifier error when no LLM judged the candidates", async () => {
    installFakeFetch({
      "POST /api/map": {
        status: 200,
        body: { status: "pending_review", pending: pendingReview("thread-2", unjudgedProposal()) },
      },
    });
    const user = userEvent.setup();
    render(<MapControl />);

    await user.type(screen.getByLabelText(/Security rule/), QUERY);
    await user.click(screen.getByRole("button", { name: "Map this control" }));

    expect(await screen.findByText("No verifier verdicts")).toBeTruthy();
    expect(screen.getByText("Verifier error: groq: RateLimitError (HTTP 429)")).toBeTruthy();
  });

  test("a blank rule is not sent", async () => {
    const fake = installFakeFetch({});
    const user = userEvent.setup();
    render(<MapControl />);

    await user.type(screen.getByLabelText(/Security rule/), "   ");
    await user.click(screen.getByRole("button", { name: "Map this control" }));

    expect(screen.getByRole("alert").textContent).toBe("Enter a rule of 1 to 4000 characters.");
    expect(fake).not.toHaveBeenCalled();
  });

  test("shows a 422 validation list from the API readably", async () => {
    installFakeFetch({
      "POST /api/map": {
        status: 422,
        body: {
          detail: [
            {
              type: "string_too_short",
              loc: ["body", "query"],
              msg: "String should have at least 1 character",
              input: "",
            },
            { type: "missing", loc: ["body", "extra"], msg: "Field required", input: null },
          ],
        },
      },
    });
    const user = userEvent.setup();
    render(<MapControl />);

    await user.type(screen.getByLabelText(/Security rule/), QUERY);
    await user.click(screen.getByRole("button", { name: "Map this control" }));

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("Invalid request (422)");
    expect(alert.textContent).toContain("body.query: String should have at least 1 character");
    expect(alert.textContent).toContain("body.extra: Field required");
  });

  test("shows a 502 when the mapping API cannot be reached", async () => {
    installFakeFetch({
      "POST /api/map": { status: 502, body: { detail: "could not reach the mapping API" } },
    });
    const user = userEvent.setup();
    render(<MapControl />);

    await user.type(screen.getByLabelText(/Security rule/), QUERY);
    await user.click(screen.getByRole("button", { name: "Map this control" }));

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("Mapping API unreachable (502)");
    expect(alert.textContent).toContain("could not reach the mapping API");
  });

  test("after the review form is sent, the saved decision replaces it", async () => {
    installFakeFetch({
      "POST /api/map": { status: 200, body: { status: "pending_review", pending: pendingReview() } },
      "POST /api/review/thread-1": { status: 200, body: savedDecision({ action: "reject", cre_ids: [] }) },
    });
    const user = userEvent.setup();
    render(<MapControl />);

    await user.type(screen.getByLabelText(/Security rule/), QUERY);
    await user.click(screen.getByRole("button", { name: "Map this control" }));
    await user.type(await screen.findByLabelText("Reviewer name (required)"), "rev-1");
    await user.click(screen.getByLabelText(/^Reject/));
    await user.click(screen.getByRole("button", { name: "Save decision" }));

    const heading = await screen.findByRole("heading", { name: "Decision saved" });
    expect(document.activeElement).toBe(heading);
    expect(screen.queryByRole("heading", { name: "Review this mapping" })).toBeNull();
  });

  test("once the decision is saved, the proposal no longer says nothing is decided", async () => {
    installFakeFetch({
      "POST /api/map": { status: 200, body: { status: "pending_review", pending: pendingReview() } },
      "POST /api/review/thread-1": { status: 200, body: savedDecision({ action: "reject", cre_ids: [] }) },
    });
    const user = userEvent.setup();
    render(<MapControl />);

    await user.type(screen.getByLabelText(/Security rule/), QUERY);
    await user.click(screen.getByRole("button", { name: "Map this control" }));

    // Before the decision: the original note, unchanged.
    expect(await screen.findByText("Unreviewed suggestions")).toBeTruthy();
    expect(screen.getByText(/^Nothing here is decided/).textContent).toBe(
      "Nothing here is decided until a reviewer accepts, rejects or corrects it. " +
        "Auto-accept is off, so every mapping waits for a human.",
    );

    await user.type(screen.getByLabelText("Reviewer name (required)"), "rev-1");
    await user.click(screen.getByLabelText(/^Reject/));
    await user.click(screen.getByRole("button", { name: "Save decision" }));
    await screen.findByRole("heading", { name: "Decision saved" });

    // After it: the proposal is still shown, but only the LLM-suggestions sentence is left.
    expect(within(candidateList()).getByText("MFA")).toBeTruthy();
    expect(screen.queryByText(/Nothing here is decided/)).toBeNull();
    expect(screen.queryByText(/every mapping waits for a human/)).toBeNull();
    expect(screen.queryByText("Unreviewed suggestions")).toBeNull();
    expect(screen.getByText(/^The verdicts and confidences/).textContent).toBe(
      "The verdicts and confidences come from an LLM verifier: they are suggestions, not answers.",
    );
  });
});
