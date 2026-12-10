// The ranked candidate list (components/map/CandidateList.tsx): each row opens and closes
// the topic's linked sections, loaded from GET /topics/{id} only when opened; a confidence
// is shown only for "match" and "related".
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { CandidateList } from "../components/map/CandidateList";
import { installFakeFetch, sentRequests } from "./fake-fetch";
import { judgedProposal, topicDetail, unjudgedProposal } from "./fixtures";

// The heading of an opened row's list of sections (topicDetail has two sections).
const SECTIONS_HEADING = { name: /linked to this topic by experts \(2\)/ };

/** The confidence bars in a row: the parts hidden from screen readers, except the chevron. */
function bars(item: HTMLElement): Element[] {
  return Array.from(item.querySelectorAll('[aria-hidden="true"]')).filter(
    (element) => element.closest("button") === null,
  );
}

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
    expect(await screen.findByRole("heading", SECTIONS_HEADING)).toBeTruthy();
    expect(details?.hidden).toBe(false);
    expect(details?.textContent).toContain("Verify that time-based OTPs have a defined lifetime.");
    expect(button.getAttribute("aria-expanded")).toBe("true");
    expect(button.getAttribute("aria-label")).toBe("Hide sections of Sessions");
    expect(button.textContent).toBe("Hide");

    await user.click(button);
    expect(screen.queryByRole("heading", SECTIONS_HEADING)).toBeNull();
    expect(details?.hidden).toBe(true);
    expect(button.getAttribute("aria-expanded")).toBe("false");
    expect(button.getAttribute("aria-label")).toBe("Show sections of Sessions");
    expect(sentRequests(fake)).toEqual(["GET /api/topics/222-222"]);
  });

  test("an opened row does not repeat the topic's name and id as a heading", async () => {
    installFakeFetch({
      "GET /api/topics/111-111": { status: 200, body: topicDetail() },
    });
    const user = userEvent.setup();
    render(<CandidateList candidates={judgedProposal().candidates} />);

    const button = screen.getByRole("button", { name: "Show sections of MFA" });
    await user.click(button);
    const details = document.getElementById(button.getAttribute("aria-controls") ?? "");
    if (details === null) {
      throw new Error("the row's details are missing");
    }

    // The only heading is the sections list's, at level 3 under the proposal's level 2.
    const sectionsHeading = await within(details).findByRole("heading", SECTIONS_HEADING);
    expect(within(details).getAllByRole("heading")).toEqual([sectionsHeading]);
    expect(sectionsHeading.tagName).toBe("H3");
    // The topic's name is in that heading for screen readers only (so opened rows do not
    // share one heading); no visible heading repeats it.
    expect(sectionsHeading.querySelector(".visually-hidden")?.textContent).toBe(
      ": Multi-factor authentication",
    );
    expect(within(details).queryByRole("heading", { name: /111-111/ })).toBeNull();
    // The parent topics line and the named list are still there.
    expect(details.textContent).toContain("Parent topics: 000-001");
    expect(within(details).getByRole("list", SECTIONS_HEADING)).toBeTruthy();
  });

  test("opening a row again loads the topic again", async () => {
    const fake = installFakeFetch({
      "GET /api/topics/111-111": { status: 200, body: topicDetail() },
    });
    const user = userEvent.setup();
    render(<CandidateList candidates={judgedProposal().candidates} />);

    const button = screen.getByRole("button", { name: "Show sections of MFA" });
    await user.click(button);
    await screen.findByRole("heading", SECTIONS_HEADING);
    await user.click(button);
    await user.click(button);
    await screen.findByRole("heading", SECTIONS_HEADING);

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

describe("CandidateList confidence", () => {
  test("match and related show the bar and '% confidence'; no match shows neither", () => {
    render(<CandidateList candidates={judgedProposal().candidates} />);
    const [mfa, sessions, logging] = screen.getAllByRole("listitem");

    expect(mfa.textContent).toContain("90% confidence");
    expect(bars(mfa)).toHaveLength(1);
    expect(sessions.textContent).toContain("40% confidence");
    expect(bars(sessions)).toHaveLength(1);
    // "no match" with the fixture's 5%: no number, no bar, no "confidence".
    expect(logging.textContent).toContain("no match");
    expect(logging.textContent).not.toContain("%");
    expect(logging.textContent).not.toContain("confidence");
    expect(bars(logging)).toHaveLength(0);
  });

  test("a candidate that was not judged shows no confidence at all", () => {
    render(<CandidateList candidates={unjudgedProposal().candidates} />);

    for (const item of screen.getAllByRole("listitem")) {
      expect(item.textContent).toContain("not judged");
      expect(item.textContent).not.toContain("%");
      expect(item.textContent).not.toContain("confidence");
      expect(bars(item)).toHaveLength(0);
    }
  });
});
