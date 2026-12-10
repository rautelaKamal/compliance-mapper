// lib/age.ts: the queue's "how long has it waited" labels, checked at every boundary.
import { describe, expect, test } from "vitest";
import { ageLabel, exactTimeLabel } from "../lib/age";

const CREATED = "2026-12-03T12:00:00Z";

/** The moment `seconds` after CREATED. */
function after(seconds: number): Date {
  return new Date(new Date(CREATED).getTime() + seconds * 1000);
}

describe("ageLabel", () => {
  test("under one minute reads 'just now'", () => {
    expect(ageLabel(CREATED, after(0))).toBe("just now");
    expect(ageLabel(CREATED, after(59))).toBe("just now");
  });

  test("a time slightly in the future (clock difference) also reads 'just now'", () => {
    expect(ageLabel(CREATED, after(-30))).toBe("just now");
  });

  test("minutes from one minute up to just under an hour", () => {
    expect(ageLabel(CREATED, after(60))).toBe("1 min ago");
    expect(ageLabel(CREATED, after(3 * 60 + 59))).toBe("3 min ago");
    expect(ageLabel(CREATED, after(59 * 60 + 59))).toBe("59 min ago");
  });

  test("hours from one hour up to just under a day", () => {
    expect(ageLabel(CREATED, after(60 * 60))).toBe("1 h ago");
    expect(ageLabel(CREATED, after(2 * 60 * 60 + 30 * 60))).toBe("2 h ago");
    expect(ageLabel(CREATED, after(24 * 60 * 60 - 1))).toBe("23 h ago");
  });

  test("days from one day on", () => {
    expect(ageLabel(CREATED, after(24 * 60 * 60))).toBe("1 d ago");
    expect(ageLabel(CREATED, after(4 * 24 * 60 * 60 + 5 * 60 * 60))).toBe("4 d ago");
    expect(ageLabel(CREATED, after(400 * 24 * 60 * 60))).toBe("400 d ago");
  });

  test("a date it cannot read says so instead of showing NaN", () => {
    expect(ageLabel("not a date", after(0))).toBe("time unknown");
  });
});

describe("exactTimeLabel", () => {
  test("writes the date, time and time zone in the given language and zone", () => {
    expect(exactTimeLabel(CREATED, "en-GB", "UTC")).toBe("3 Dec 2026, 12:00 UTC");
  });

  test("returns a date it cannot read unchanged", () => {
    expect(exactTimeLabel("not a date", "en-GB", "UTC")).toBe("not a date");
  });
});
