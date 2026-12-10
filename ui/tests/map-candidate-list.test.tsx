// The ranked candidate list (components/map/CandidateList.tsx): each row opens and closes
// the topic's linked sections, loaded from GET /topics/{id} only when opened.
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { CandidateList } from "../components/map/CandidateList";
import { installFakeFetch, sentRequests } from "./fake-fetch";
import { judgedProposal, topicDetail } from "./fixtures";

describe("CandidateList", () => {
  test("loads nothing until a row is opened", () => {
    const fake = installFakeFetch({});
    render(<CandidateList candidates={judgedProposal().candidates} />);

    expect(screen.getAllByRole("listitem")).toHaveLength(3);
    expect(screen.getAllByRole("button", { name: /^Show sections of / })).toHaveLength(3);
    expect(fake).not.toHaveBeenCalled();
  });

  test("a row expands to the topic's sections and collapses again", async () => {
    const fake = installFakeFetch({
      "GET /api/topics/222-222": { status: 200, body: topicDetail("222-222", "Session management") },
    });
    const user = userEvent.setup();
    render(<CandidateList candidates={judgedProposal().candidates} />);

    const button = screen.getByRole("button", { name: "Show sections of Sessions" });
    const details = document.getElementById(button.getAttribute("aria-controls") ?? "");
    expect(details).not.toBeNull();
    expect(details?.hidden).toBe(true);
    expect(button.getAttribute("aria-expanded")).toBe("false");

    await user.click(button);
    expect(await screen.findByRole("heading", { name: /Session management/ })).toBeTruthy();
    expect(details?.hidden).toBe(false);
    expect(details?.textContent).toContain("Verify that time-based OTPs have a defined lifetime.");
    expect(button.getAttribute("aria-expanded")).toBe("true");
    expect(button.getAttribute("aria-label")).toBe("Hide sections of Sessions");
    expect(button.textContent).toBe("Hide");

    await user.click(button);
    expect(screen.queryByRole("heading", { name: /Session management/ })).toBeNull();
    expect(details?.hidden).toBe(true);
    expect(button.getAttribute("aria-expanded")).toBe("false");
    expect(button.getAttribute("aria-label")).toBe("Show sections of Sessions");
    expect(sentRequests(fake)).toEqual(["GET /api/topics/222-222"]);
  });

  test("opening a row again loads the topic again", async () => {
    const fake = installFakeFetch({
      "GET /api/topics/111-111": { status: 200, body: topicDetail() },
    });
    const user = userEvent.setup();
    render(<CandidateList candidates={judgedProposal().candidates} />);

    const button = screen.getByRole("button", { name: "Show sections of MFA" });
    await user.click(button);
    await screen.findByRole("heading", { name: /Multi-factor authentication/ });
    await user.click(button);
    await user.click(button);
    await screen.findByRole("heading", { name: /Multi-factor authentication/ });

    expect(sentRequests(fake)).toEqual(["GET /api/topics/111-111", "GET /api/topics/111-111"]);
  });

  test("an unknown topic shows the API's 404 inside the row", async () => {
    installFakeFetch({
      "GET /api/topics/333-333": { status: 404, body: { detail: "no topic with id 333-333" } },
    });
    const user = userEvent.setup();
    render(<CandidateList candidates={judgedProposal().candidates} />);

    await user.click(screen.getByRole("button", { name: "Show sections of Logging" }));

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("Not found (404)");
    expect(alert.textContent).toContain("no topic with id 333-333");
  });
});
