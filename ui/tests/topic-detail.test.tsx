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
    const table = screen.getByRole("table", { name: /linked to this topic by experts \(2\)/ });
    const rows = within(table).getAllByRole("row").slice(1);
    const firstCells = within(rows[0]).getAllByRole("cell").map((cell) => cell.textContent);
    expect(firstCells.slice(0, 3)).toEqual([
      "ASVS",
      "V2.8.1",
      "Verify that time-based OTPs have a defined lifetime.",
    ]);
    const link = within(rows[0]).getByRole("link", { name: /Open ASVS V2.8.1/ });
    expect(link.getAttribute("href")).toBe("https://example.org/asvs#v2.8.1");
    expect(link.getAttribute("target")).toBe("_blank");
    expect(link.getAttribute("rel")).toBe("noopener noreferrer");
    expect(within(rows[1]).queryByRole("link")).toBeNull();
    expect(screen.getByRole("link", { name: "000-001" }).getAttribute("href")).toBe("/topics/000-001");
    expect(sentRequests(fake)).toEqual(["GET /api/topics/111-111"]);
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
