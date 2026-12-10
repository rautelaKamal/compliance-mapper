// The shared building blocks in components/ui/: the verdict badge and the confidence bar.
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ConfidenceBar, confidencePercent } from "../components/ui/ConfidenceBar";
import { VerdictBadge } from "../components/ui/VerdictBadge";

describe("VerdictBadge", () => {
  it("writes each verdict out in words, so it reads without colour", () => {
    const { rerender } = render(<VerdictBadge verdict="match" />);
    expect(screen.getByText("match")).toBeTruthy();
    rerender(<VerdictBadge verdict="related" />);
    expect(screen.getByText("related")).toBeTruthy();
    rerender(<VerdictBadge verdict="no_match" />);
    expect(screen.getByText("no match")).toBeTruthy();
    rerender(<VerdictBadge verdict={null} />);
    expect(screen.getByText("not judged")).toBeTruthy();
  });
});

describe("confidencePercent", () => {
  it("rounds to a whole percentage and keeps it between 0% and 100%", () => {
    expect(confidencePercent(0.85)).toBe("85%");
    expect(confidencePercent(0.004)).toBe("0%");
    expect(confidencePercent(1)).toBe("100%");
    expect(confidencePercent(1.2)).toBe("100%");
    expect(confidencePercent(-0.1)).toBe("0%");
    expect(confidencePercent(null)).toBe("no confidence");
  });
});

describe("ConfidenceBar", () => {
  it("shows the percentage as text and hides the bar from screen readers", () => {
    const { container } = render(<ConfidenceBar confidence={0.7} />);
    expect(screen.getByText("70%")).toBeTruthy();
    const bar = container.querySelector('[aria-hidden="true"]');
    expect(bar).not.toBeNull();
  });

  it("says when there is no confidence", () => {
    render(<ConfidenceBar confidence={null} />);
    expect(screen.getByText("no confidence")).toBeTruthy();
  });
});
