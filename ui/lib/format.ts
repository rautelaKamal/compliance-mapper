// Small text helpers for showing API values. Pure functions, so they are easy to test.

import type { SavedDecision, Verdict } from "./api-types";

/** The verifier's verdict in words; null means the candidate was not judged. */
export function verdictLabel(verdict: Verdict | null): string {
  if (verdict === null) {
    return "not judged";
  }
  if (verdict === "no_match") {
    return "no match";
  }
  return verdict;
}

/** A confidence (0..1) with two decimals, or "none" when the verifier gave none. */
export function formatConfidence(confidence: number | null): string {
  return confidence === null ? "none" : confidence.toFixed(2);
}

/** A saved decision's action in words; auto_accept is spelled out because no human decided. */
export function actionLabel(action: SavedDecision["action"]): string {
  if (action === "auto_accept") {
    return "auto-accepted (no human review)";
  }
  return action;
}

/**
 * True for an http(s) address. Section links come from OpenCRE data; anything else (for
 * example a "javascript:" address) is shown as text, never as a clickable link.
 */
export function isWebLink(address: string): boolean {
  const lower = address.toLowerCase();
  return lower.startsWith("https://") || lower.startsWith("http://");
}
