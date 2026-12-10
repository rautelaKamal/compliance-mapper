// How long a mapping has been waiting, in words. Pure functions (the current time is passed
// in), so they are easy to test at the boundaries.

const MINUTE_MS = 60 * 1000;
const HOUR_MS = 60 * MINUTE_MS;
const DAY_MS = 24 * HOUR_MS;

/**
 * A short age such as "just now", "3 min ago", "2 h ago" or "4 d ago", for the review queue.
 *
 * Each unit is rounded down, so "1 h ago" means at least one full hour. Less than a minute,
 * or a time slightly in the future (the server's clock can differ from this one), reads
 * "just now". A date the browser cannot read gives "time unknown" rather than "NaN d ago".
 */
export function ageLabel(createdAtIso: string, now: Date): string {
  const createdMs = new Date(createdAtIso).getTime();
  if (Number.isNaN(createdMs)) {
    return "time unknown";
  }
  const waitedMs = now.getTime() - createdMs;
  if (waitedMs < MINUTE_MS) {
    return "just now";
  }
  if (waitedMs < HOUR_MS) {
    return `${Math.floor(waitedMs / MINUTE_MS)} min ago`;
  }
  if (waitedMs < DAY_MS) {
    return `${Math.floor(waitedMs / HOUR_MS)} h ago`;
  }
  return `${Math.floor(waitedMs / DAY_MS)} d ago`;
}

/**
 * The exact time as people read it, e.g. "3 Dec 2026, 12:00 UTC", with the time zone named
 * so nobody has to guess it. By default it uses the reader's own language and time zone;
 * tests pass both, so the text is the same on every machine. A date the browser cannot read
 * is returned as it came.
 */
export function exactTimeLabel(createdAtIso: string, locale?: string, timeZone?: string): string {
  const created = new Date(createdAtIso);
  if (Number.isNaN(created.getTime())) {
    return createdAtIso;
  }
  return created.toLocaleString(locale, {
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    timeZone,
    timeZoneName: "short",
  });
}
