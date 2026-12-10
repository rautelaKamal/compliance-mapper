// The Map page while POST /map runs (components/map/MappingProgress.tsx, used by
// components/MapControl.tsx): the status line, the disabled button, the skeleton and the
// elapsed-seconds counter.
import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, test, vi } from "vitest";
import { MapControl } from "../components/MapControl";
import { ElapsedSeconds } from "../components/map/MappingProgress";
import { QUERY, pendingReview } from "./fixtures";

// The status line's text while mapping (522: topics in the live search index).
const MAPPING_STATUS = "Searching 522 topics… verifying with the LLM";

/**
 * Replace fetch with one whose answer waits until the test calls `answer`, so the test can
 * look at the page while the request is still running.
 */
function installWaitingFetch() {
  const holder: { resolve: (response: Response) => void } = { resolve: () => {} };
  const fake = vi.fn(
    () =>
      new Promise<Response>((resolve) => {
        holder.resolve = resolve;
      }),
  );
  vi.stubGlobal("fetch", fake);
  return {
    fake,
    answer: (body: unknown) =>
      holder.resolve(
        new Response(JSON.stringify(body), {
          status: 200,
          headers: { "content-type": "application/json" },
        }),
      ),
  };
}

afterEach(() => {
  vi.useRealTimers();
});

describe("MapControl while mapping", () => {
  test("says what it is doing, disables the button and shows a skeleton", async () => {
    const { fake, answer } = installWaitingFetch();
    const user = userEvent.setup();
    render(<MapControl />);

    await user.type(screen.getByLabelText(/Security rule/), QUERY);
    await user.click(screen.getByRole("button", { name: "Map this control" }));

    expect(screen.getByRole("status").textContent).toBe(MAPPING_STATUS);
    const button = screen.getByRole("button", { name: "Mapping…" }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(screen.getByTestId("results-skeleton").getAttribute("aria-hidden")).toBe("true");
    expect(screen.getByText("0 s elapsed")).toBeTruthy();
    expect(screen.queryByText("No mapping yet")).toBeNull();
    expect(fake).toHaveBeenCalledTimes(1);

    await act(async () => {
      answer({ status: "pending_review", pending: pendingReview() });
    });

    expect(await screen.findByRole("heading", { name: "Suggested topics" })).toBeTruthy();
    expect(screen.getByRole("status").textContent).toBe(
      "Done: 3 suggested topics, waiting for review.",
    );
    expect(
      (screen.getByRole("button", { name: "Map this control" }) as HTMLButtonElement).disabled,
    ).toBe(false);
    expect(screen.queryByTestId("results-skeleton")).toBeNull();
    expect(screen.queryByText(/elapsed/)).toBeNull();
  });

  test("the elapsed seconds are not part of the status line", async () => {
    installWaitingFetch();
    const user = userEvent.setup();
    render(<MapControl />);

    await user.type(screen.getByLabelText(/Security rule/), QUERY);
    await user.click(screen.getByRole("button", { name: "Map this control" }));

    // A live region that changed every second would keep interrupting a screen reader.
    expect(screen.getByRole("status").textContent).not.toContain("elapsed");
  });
});

describe("ElapsedSeconds", () => {
  test("counts the seconds since it appeared", () => {
    vi.useFakeTimers();
    render(<ElapsedSeconds />);
    expect(screen.getByText("0 s elapsed")).toBeTruthy();

    act(() => {
      vi.advanceTimersByTime(3000);
    });
    expect(screen.getByText("3 s elapsed")).toBeTruthy();

    act(() => {
      vi.advanceTimersByTime(59_000);
    });
    expect(screen.getByText("62 s elapsed")).toBeTruthy();
  });
});
