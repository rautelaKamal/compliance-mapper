// The Map page's example chips and its empty state (components/map/ExampleRules.tsx,
// components/map/MapEmptyState.tsx, used by components/MapControl.tsx).
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { MapControl } from "../components/MapControl";
import { EXAMPLE_RULES } from "../components/map/ExampleRules";
import { installFakeFetch, sentBody } from "./fake-fetch";
import { pendingReview } from "./fixtures";

// The empty state's first words, enough to find it.
const EMPTY_TEXT = /You.ll get up to 10 OpenCRE topics, each judged by an LLM/;

describe("Example rules", () => {
  test("are exactly the four rules the lead checked", () => {
    installFakeFetch({});
    render(<MapControl />);

    const list = screen.getByRole("list", { name: "Try an example" });
    expect(within(list).getAllByRole("button").map((button) => button.textContent)).toEqual([
      "All admin logins need an OTP",
      "Passwords must be hashed with a slow, salted algorithm",
      "All admin actions must be logged",
      "Data sent over the network must be encrypted with TLS",
    ]);
    expect(EXAMPLE_RULES).toHaveLength(4);
  });

  test("clicking one fills the rule field and sends nothing", async () => {
    const fake = installFakeFetch({});
    const user = userEvent.setup();
    render(<MapControl />);

    const field = screen.getByLabelText(/Security rule/) as HTMLTextAreaElement;
    await user.type(field, "something else");
    await user.click(screen.getByRole("button", { name: "All admin actions must be logged" }));

    expect(field.value).toBe("All admin actions must be logged");
    expect(screen.getByText("32 / 4000 characters")).toBeTruthy();
    expect(fake).not.toHaveBeenCalled();
    expect(screen.getByRole("status").textContent).toBe("");
  });

  test("the filled-in example is what gets sent", async () => {
    const fake = installFakeFetch({
      "POST /api/map": { status: 200, body: { status: "pending_review", pending: pendingReview() } },
    });
    const user = userEvent.setup();
    render(<MapControl />);

    await user.click(screen.getByRole("button", { name: "All admin logins need an OTP" }));
    await user.click(screen.getByRole("button", { name: "Map this control" }));

    await screen.findByRole("heading", { name: "Suggested topics" });
    expect(sentBody(fake, 0)).toEqual({ query: "All admin logins need an OTP" });
  });

  test("clicking one removes the 'enter a rule' message", async () => {
    installFakeFetch({});
    const user = userEvent.setup();
    render(<MapControl />);

    await user.click(screen.getByRole("button", { name: "Map this control" }));
    expect(screen.getByRole("alert").textContent).toBe("Enter a rule of 1 to 4000 characters.");
    await user.click(screen.getByRole("button", { name: "All admin logins need an OTP" }));

    expect(screen.queryByRole("alert")).toBeNull();
  });
});

describe("Empty state", () => {
  test("explains what comes back before the first mapping", () => {
    installFakeFetch({});
    render(<MapControl />);

    expect(screen.getByText("No mapping yet")).toBeTruthy();
    expect(screen.getByText(EMPTY_TEXT).textContent).toBe(
      "You’ll get up to 10 OpenCRE topics, each judged by an LLM. Nothing is decided " +
        "until a reviewer accepts, rejects or corrects the mapping.",
    );
  });

  test("goes away once a mapping came back", async () => {
    installFakeFetch({
      "POST /api/map": { status: 200, body: { status: "pending_review", pending: pendingReview() } },
    });
    const user = userEvent.setup();
    render(<MapControl />);

    await user.click(screen.getByRole("button", { name: "All admin logins need an OTP" }));
    await user.click(screen.getByRole("button", { name: "Map this control" }));

    await screen.findByRole("heading", { name: "Suggested topics" });
    expect(screen.queryByText("No mapping yet")).toBeNull();
    expect(screen.queryByText(EMPTY_TEXT)).toBeNull();
  });

  test("is not shown under an API error", async () => {
    installFakeFetch({
      "POST /api/map": { status: 502, body: { detail: "could not reach the mapping API" } },
    });
    const user = userEvent.setup();
    render(<MapControl />);

    await user.click(screen.getByRole("button", { name: "All admin logins need an OTP" }));
    await user.click(screen.getByRole("button", { name: "Map this control" }));

    await screen.findByRole("alert");
    expect(screen.queryByText("No mapping yet")).toBeNull();
  });
});
