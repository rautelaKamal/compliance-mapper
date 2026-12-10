import type { Verdict } from "../../lib/api-types";

/**
 * Whether a candidate's confidence is shown at all: only when the verdict is "match" or
 * "related". Next to "no match" a bare percentage reads as a match score ("no match 95%"
 * looks like a 95% match), and a candidate that was not judged (null) has no confidence.
 * Every place that shows a confidence asks this, so the rule lives in one place.
 */
export function showsConfidence(verdict: Verdict | null): boolean {
  return verdict === "match" || verdict === "related";
}
