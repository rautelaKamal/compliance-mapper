import { render, screen, within } from "@testing-library/react";
import { describe, expect, test } from "vitest";
import { TopicDetailView } from "../components/TopicDetailView";
import { installFakeFetch, sentRequests } from "./fake-fetch";
import { topicDetail } from "./fixtures";

describe("TopicDetailView", () => {
  test("shows the topic's name and its linked sections with standard, id, text and link", async () => {
    const fake = installFakeFetch({ "GET /api/topics/111-111": { status: 200, body: topicDetail() } });
    render(<TopicDetailView creId="111-111" headingLevel={2} />);

    expect(
      await screen.findByRole("heading", { level: 2, name: "Multi-factor authentication 111-111" }),
    ).toBeTruthy();
    // The sections are a list named by a heading one level below the topic's.
    expect(
      screen.getByRole("heading", { level: 3, name: /linked to this topic by experts \(2\)/ }),
    ).toBeTruthy();
    const list = screen.getByRole("list", { name: /linked to this topic by experts \(2\)/ });
    const items = within(list).getAllByRole("listitem");
    expect(items).toHaveLength(2);
    expect(within(items[0]).getByText("ASVS")).toBeTruthy();
    expect(within(items[0]).getByText("V2.8.1")).toBeTruthy();
    expect(
      within(items[0]).getByText("Verify that time-based OTPs have a defined lifetime."),
    ).toBeTruthy();
    const link = within(items[0]).getByRole("link", { name: /Open ASVS V2.8.1/ });
    expect(link.getAttribute("href")).toBe("https://example.org/asvs#v2.8.1");
    expect(link.getAttribute("target")).toBe("_blank");
    expect(link.getAttribute("rel")).toBe("noopener noreferrer");
    expect(within(items[1]).queryByRole("link")).toBeNull();
    expect(within(items[1]).getByText("No link")).toBeTruthy();
    expect(screen.getByRole("link", { name: "000-001" }).getAttribute("href")).toBe("/topics/000-001");
    expect(sentRequests(fake)).toEqual(["GET /api/topics/111-111"]);
  });

  test("keeps the name heading by default, as on the topic page", async () => {
    installFakeFetch({ "GET /api/topics/111-111": { status: 200, body: topicDetail() } });
    render(<TopicDetailView creId="111-111" headingLevel={3} />);

    expect(
      await screen.findByRole("heading", { level: 3, name: "Multi-factor authentication 111-111" }),
    ).toBeTruthy();
    expect(
      screen.getByRole("heading", { level: 4, name: /linked to this topic by experts \(2\)/ }),
    ).toBeTruthy();
  });

  test("without the title, the list's heading takes the title's level and the rest stays", async () => {
    installFakeFetch({ "GET /api/topics/111-111": { status: 200, body: topicDetail() } });
    render(<TopicDetailView creId="111-111" headingLevel={3} showTitle={false} />);

    // The list's heading carries the topic's name for screen readers only, so several
    // opened rows do not all have the same heading; nothing shows the name on screen.
    const listHeading = await screen.findByRole("heading", {
      level: 3,
      name: "Sections of standards linked to this topic by experts (2): Multi-factor authentication",
    });
    expect(listHeading.querySelector(".visually-hidden")?.textContent).toBe(
      ": Multi-factor authentication",
    );
    // No heading with the topic's name as its title: the list's is the only one.
    expect(screen.getAllByRole("heading")).toEqual([listHeading]);
    expect(screen.queryByText("Multi-factor authentication")).toBeNull();
    // The parent topics line and the list, still named by its heading.
    expect(screen.getByText(/^Parent topics:/).textContent).toBe("Parent topics: 000-001");
    expect(screen.getByRole("link", { name: "000-001" }).getAttribute("href")).toBe("/topics/000-001");
    const list = screen.getByRole("list", { name: /linked to this topic by experts \(2\)/ });
    expect(within(list).getAllByRole("listitem")).toHaveLength(2);
  });

  test("a section address that is not http(s) is shown as text, not as a link", async () => {
    const topic = topicDetail();
    topic.linked_sections = [{ ...topic.linked_sections[0], hyperlink: "javascript:alert(1)" }];
    installFakeFetch({ "GET /api/topics/111-111": { status: 200, body: topic } });
    render(<TopicDetailView creId="111-111" headingLevel={3} />);

    expect(await screen.findByText("javascript:alert(1)")).toBeTruthy();
    expect(screen.queryByRole("link", { name: /Open/ })).toBeNull();
  });

  test("shows the API's 404 for an unknown topic", async () => {
    installFakeFetch({
      "GET /api/topics/999-999": { status: 404, body: { detail: "no topic with id 999-999" } },
    });
    render(<TopicDetailView creId="999-999" headingLevel={2} />);

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("Not found (404)");
    expect(alert.textContent).toContain("no topic with id 999-999");
  });
});
