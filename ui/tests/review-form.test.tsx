import { render, screen, within } from "@testing-library/react";
import userEvent, { type UserEvent } from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import { ReviewForm } from "../components/ReviewForm";
import { installFakeFetch, sentBody, sentRequests, type FakeReply } from "./fake-fetch";
import { pendingReview, savedDecision, topicDetail } from "./fixtures";

/** Render the form for thread-1 with the given fake API answers. */
function setup(replies: Record<string, FakeReply>) {
  const fake = installFakeFetch(replies);
  const onDecided = vi.fn();
  const user = userEvent.setup();
  render(<ReviewForm pending={pendingReview()} onDecided={onDecided} />);
  return { fake, onDecided, user };
}

/** Type the reviewer's name. */
async function typeReviewer(user: UserEvent, name: string) {
  await user.type(screen.getByLabelText("Reviewer name (required)"), name);
}

const SAVE = { name: "Save decision" };

describe("ReviewForm decision choice", () => {
  test("is three radio buttons in a 'Decision' group, none chosen at first", async () => {
    const { fake, user } = setup({});

    const group = screen.getByRole("group", { name: "Decision" });
    const radios = within(group).getAllByRole("radio") as HTMLInputElement[];
    expect(radios.map((radio) => radio.value)).toEqual(["accept", "reject", "correct"]);
    expect(radios.map((radio) => radio.checked)).toEqual([false, false, false]);
    expect(within(group).getByRole("radio", { name: /^Accept/ })).toBe(radios[0]);
    expect(within(group).getByRole("radio", { name: /^Reject/ })).toBe(radios[1]);
    expect(within(group).getByRole("radio", { name: /^Correct/ })).toBe(radios[2]);

    await user.click(screen.getByLabelText(/^Reject/));
    expect(radios.map((radio) => radio.checked)).toEqual([false, true, false]);
    expect(fake).not.toHaveBeenCalled();
  });

  test("accept lists the proposed topics with their suggested verdict and confidence", async () => {
    const { user } = setup({});

    await user.click(screen.getByLabelText(/^Accept/));

    const group = screen.getByRole("group", { name: "Topics to accept (tick one or more)" });
    expect(
      within(group)
        .getAllByRole("checkbox")
        .map((box) => box.closest("li")?.textContent),
    ).toEqual([
      "MFA (111-111) suggested: match 90%",
      "Sessions (222-222) suggested: related 40%",
      "Logging (333-333) suggested: no match 5%",
    ]);
  });
});

describe("ReviewForm request bodies", () => {
  test("accept sends the ticked proposed topics in the proposal's order", async () => {
    const saved = savedDecision({ cre_ids: ["111-111", "222-222"] });
    const { fake, onDecided, user } = setup({
      "POST /api/review/thread-1": { status: 200, body: saved },
    });

    await typeReviewer(user, "  rev-1  ");
    await user.click(screen.getByLabelText(/^Accept/));
    await user.click(screen.getByLabelText(/^Sessions \(222-222\)/));
    await user.click(screen.getByLabelText(/^MFA \(111-111\)/));
    await user.click(screen.getByRole("button", SAVE));

    expect(sentRequests(fake)).toEqual(["POST /api/review/thread-1"]);
    expect(sentBody(fake, 0)).toEqual({
      action: "accept",
      cre_ids: ["111-111", "222-222"],
      reviewer: "rev-1",
      note: null,
    });
    expect(onDecided).toHaveBeenCalledWith(saved);
  });

  test("reject sends no topic ids, even if some were ticked before", async () => {
    const { fake, user } = setup({
      "POST /api/review/thread-1": { status: 200, body: savedDecision({ action: "reject", cre_ids: [] }) },
    });

    await typeReviewer(user, "rev-1");
    await user.click(screen.getByLabelText(/^Accept/));
    await user.click(screen.getByLabelText(/^MFA \(111-111\)/));
    await user.click(screen.getByLabelText(/^Reject/));
    await user.type(screen.getByLabelText("Note (optional)"), "none of these fit");
    await user.click(screen.getByRole("button", SAVE));

    expect(sentBody(fake, 0)).toEqual({
      action: "reject",
      cre_ids: [],
      reviewer: "rev-1",
      note: "none of these fit",
    });
  });

  test("correct checks each id with the API, shows its name, then sends the ids", async () => {
    const { fake, user } = setup({
      "GET /api/topics/444-444": { status: 200, body: topicDetail("444-444", "Password policy") },
      "POST /api/review/thread-1": {
        status: 200,
        body: savedDecision({ action: "correct", cre_ids: ["444-444"] }),
      },
    });

    await typeReviewer(user, "rev-1");
    await user.click(screen.getByLabelText(/^Correct/));
    await user.type(screen.getByLabelText("Topic id"), "444-444");
    await user.click(screen.getByRole("button", { name: "Check and add" }));

    const list = await screen.findByRole("list", { name: "Checked topics" });
    expect(list.textContent).toContain("Password policy 444-444");
    await user.click(screen.getByRole("button", SAVE));

    expect(sentRequests(fake)).toEqual(["GET /api/topics/444-444", "POST /api/review/thread-1"]);
    expect(sentBody(fake, 1)).toEqual({
      action: "correct",
      cre_ids: ["444-444"],
      reviewer: "rev-1",
      note: null,
    });
  });

  test("Enter in the topic id field checks the id instead of sending the form", async () => {
    const { fake, user } = setup({
      "GET /api/topics/444-444": { status: 200, body: topicDetail("444-444", "Password policy") },
    });

    await typeReviewer(user, "rev-1");
    await user.click(screen.getByLabelText(/^Correct/));
    await user.type(screen.getByLabelText("Topic id"), "444-444{Enter}");

    expect(await screen.findByRole("list", { name: "Checked topics" })).toBeTruthy();
    expect(sentRequests(fake)).toEqual(["GET /api/topics/444-444"]);
  });

  test("an unknown topic id is not added and the API's 404 is shown", async () => {
    const { user } = setup({
      "GET /api/topics/999-999": { status: 404, body: { detail: "no topic with id 999-999" } },
    });

    await user.click(screen.getByLabelText(/^Correct/));
    await user.type(screen.getByLabelText("Topic id"), "999-999");
    await user.click(screen.getByRole("button", { name: "Check and add" }));

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("Not found (404)");
    expect(alert.textContent).toContain("no topic with id 999-999");
    expect(screen.queryByRole("list", { name: "Checked topics" })).toBeNull();
  });

  test("a missing reviewer name or action is reported and nothing is sent", async () => {
    const { fake, user } = setup({});

    await user.click(screen.getByRole("button", SAVE));
    expect(screen.getByRole("alert").textContent).toBe("Enter the reviewer's name.");

    await typeReviewer(user, "rev-1");
    await user.click(screen.getByRole("button", SAVE));
    expect(screen.getByRole("alert").textContent).toBe("Choose accept, reject or correct.");

    await user.click(screen.getByLabelText(/^Accept/));
    await user.click(screen.getByRole("button", SAVE));
    expect(screen.getByRole("alert").textContent).toBe(
      "Tick at least one proposed topic to accept.",
    );
    expect(fake).not.toHaveBeenCalled();
  });

  test("the missing-name message goes away as soon as a name is typed", async () => {
    const { fake, user } = setup({});

    await user.click(screen.getByRole("button", SAVE));
    expect(screen.getByRole("alert").textContent).toBe("Enter the reviewer's name.");

    await typeReviewer(user, "rev-1");
    expect(screen.queryByRole("alert")).toBeNull();
    expect(fake).not.toHaveBeenCalled();
  });

  test("changing the action, the ticks, the note or the corrected topics also removes it", async () => {
    const { fake, user } = setup({
      "GET /api/topics/444-444": { status: 200, body: topicDetail("444-444", "Password policy") },
    });
    await typeReviewer(user, "rev-1");

    await user.click(screen.getByRole("button", SAVE));
    expect(screen.getByRole("alert").textContent).toBe("Choose accept, reject or correct.");
    await user.click(screen.getByLabelText(/^Accept/));
    expect(screen.queryByRole("alert")).toBeNull();

    await user.click(screen.getByRole("button", SAVE));
    expect(screen.getByRole("alert").textContent).toBe(
      "Tick at least one proposed topic to accept.",
    );
    await user.click(screen.getByLabelText(/^MFA \(111-111\)/));
    expect(screen.queryByRole("alert")).toBeNull();

    await user.click(screen.getByLabelText(/^Correct/));
    await user.click(screen.getByRole("button", SAVE));
    expect(screen.getByRole("alert").textContent).toBe("Add at least one topic id and check it.");
    await user.type(screen.getByLabelText("Note (optional)"), "x");
    expect(screen.queryByRole("alert")).toBeNull();

    await user.click(screen.getByRole("button", SAVE));
    expect(screen.getByRole("alert").textContent).toBe("Add at least one topic id and check it.");
    await user.type(screen.getByLabelText("Topic id"), "444-444");
    await user.click(screen.getByRole("button", { name: "Check and add" }));
    await screen.findByRole("list", { name: "Checked topics" });
    expect(screen.queryByRole("alert")).toBeNull();
    expect(sentRequests(fake)).toEqual(["GET /api/topics/444-444"]);
  });
});

describe("ReviewForm API errors", () => {
  /** Reject the mapping with an API that answers `reply`, and return the alert's text. */
  async function rejectAndReadAlert(reply: FakeReply): Promise<string> {
    const { user } = setup({ "POST /api/review/thread-1": reply });
    await typeReviewer(user, "rev-1");
    await user.click(screen.getByLabelText(/^Reject/));
    await user.click(screen.getByRole("button", SAVE));
    return (await screen.findByRole("alert")).textContent ?? "";
  }

  test("404: unknown mapping", async () => {
    const text = await rejectAndReadAlert({
      status: 404,
      body: { detail: "no mapping with thread id thread-1" },
    });
    expect(text).toContain("Not found (404)");
    expect(text).toContain("no mapping with thread id thread-1");
  });

  test("409: already decided", async () => {
    const text = await rejectAndReadAlert({
      status: 409,
      body: { detail: "mapping thread-1 was already decided" },
    });
    expect(text).toContain("Already decided (409)");
    expect(text).toContain("mapping thread-1 was already decided");
  });

  test("422 with a text detail: the workflow refused the decision", async () => {
    const text = await rejectAndReadAlert({
      status: 422,
      body: { detail: "the decision does not fit the proposal" },
    });
    expect(text).toContain("Refused (422)");
    expect(text).toContain("the decision does not fit the proposal");
  });

  test("422 with a list detail: the body was invalid", async () => {
    const text = await rejectAndReadAlert({
      status: 422,
      body: {
        detail: [{ type: "value_error", loc: ["body"], msg: "Value error, reject takes no cre_ids" }],
      },
    });
    expect(text).toContain("Invalid request (422)");
    expect(text).toContain("body: Value error, reject takes no cre_ids");
  });

  test("413 with a plain-text body", async () => {
    const text = await rejectAndReadAlert({ status: 413, body: "Content Too Large" });
    expect(text).toContain("Request too large (413)");
    expect(text).toContain("Content Too Large");
  });
});
