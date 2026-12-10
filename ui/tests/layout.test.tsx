// The page frame: the top bar's navigation (and which page it marks as current), the footer
// note, and the root layout that puts them around every page.
import { render, screen, within } from "@testing-library/react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, test, vi } from "vitest";
import RootLayout from "../app/layout";
import { SiteFooter } from "../components/shell/SiteFooter";
import { SiteHeader } from "../components/shell/SiteHeader";

// The address the mocked usePathname returns; each test sets it before rendering.
const currentPage = vi.hoisted(() => ({ pathname: "/" }));
vi.mock("next/navigation", () => ({ usePathname: () => currentPage.pathname }));

// next/font only works inside a Next.js build; tests get a stand-in of the same shape.
vi.mock("next/font/google", () => ({
  Inter: () => ({ className: "inter", variable: "test-font-inter", style: { fontFamily: "Inter" } }),
}));

const FOOTER_NOTE =
  "No login yet: anyone who can open this UI can save review decisions. Run it only where you trust everyone who can reach it.";

/** The links of the main navigation, as rendered by the top bar. */
function navLinks(): HTMLElement[] {
  const nav = screen.getByRole("navigation", { name: "Main" });
  return within(nav).getAllByRole("link");
}

describe("SiteHeader", () => {
  test("shows the product name as text and links Map, Review queue and About", () => {
    currentPage.pathname = "/";
    render(<SiteHeader />);

    const banner = screen.getByRole("banner");
    expect(within(banner).getByText("compliance-mapper")).toBeTruthy();
    expect(screen.queryByRole("link", { name: "compliance-mapper" })).toBeNull();
    const links = navLinks();
    expect(links.map((link) => link.textContent)).toEqual(["Map", "Review queue", "About"]);
    expect(links.map((link) => link.getAttribute("href"))).toEqual(["/", "/review", "/about"]);
  });

  test.each([
    ["/", "Map"],
    ["/review", "Review queue"],
    ["/about", "About"],
  ])("on %s only the %s link has aria-current=page", (pathname, current) => {
    currentPage.pathname = pathname;
    render(<SiteHeader />);

    const marked = navLinks().filter((link) => link.getAttribute("aria-current") === "page");
    expect(marked.map((link) => link.textContent)).toEqual([current]);
  });

  test("a page outside the navigation (a topic) marks no link as current", () => {
    currentPage.pathname = "/topics/111-111";
    render(<SiteHeader />);

    expect(navLinks().filter((link) => link.hasAttribute("aria-current"))).toEqual([]);
  });
});

describe("SiteFooter", () => {
  test("says that there is no login yet", () => {
    render(<SiteFooter />);

    expect(within(screen.getByRole("contentinfo")).getByText(FOOTER_NOTE)).toBeTruthy();
  });
});

describe("RootLayout", () => {
  test("puts the skip link first, the page in main#main, and the font variable on <html>", () => {
    currentPage.pathname = "/";
    // The layout renders <html>, which cannot sit inside a test container, so it is
    // rendered to markup and read back as a document.
    const markup = renderToStaticMarkup(
      <RootLayout>
        <p>Page body</p>
      </RootLayout>,
    );
    const page = new DOMParser().parseFromString(markup, "text/html");

    expect(page.documentElement.getAttribute("lang")).toBe("en");
    expect(page.documentElement.className).toContain("test-font-inter");
    const first = page.body.firstElementChild;
    expect(first?.tagName).toBe("A");
    expect(first?.getAttribute("href")).toBe("#main");
    expect(first?.textContent).toBe("Skip to content");
    expect(page.querySelector("main#main")?.textContent).toBe("Page body");
    expect(page.querySelector("header nav")).not.toBeNull();
    expect(page.querySelector("footer")?.textContent?.replace(/\s+/g, " ").trim()).toBe(
      FOOTER_NOTE,
    );
  });
});
