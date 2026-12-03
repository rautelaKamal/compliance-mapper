// Turns an API failure (status + detail) into text a reviewer can read. The codes and their
// meaning are the ones docs/API.md lists, plus 502 (and 500 without a token) from this
// app's own forwarding.

import type { ErrorDetail, ValidationIssue } from "./api-types";

// A readable error: a short title and one line per problem.
export type ErrorText = { title: string; lines: string[] };

/** Describe a failed call: a title from the status, and the API's detail as lines. */
export function describeApiError(status: number, detail: ErrorDetail): ErrorText {
  const lines = typeof detail === "string" ? [detail] : detail.map(formatIssue);
  return { title: errorTitle(status, detail), lines };
}

/**
 * A short title for an HTTP status.
 *
 * A 422 has two meanings in this API: a text detail means the workflow refused the decision
 * (e.g. it accepts a topic that was not proposed); a list means the request body itself was
 * invalid (FastAPI's checks).
 */
export function errorTitle(status: number, detail: ErrorDetail): string {
  if (status === 0) {
    return "No answer";
  }
  if (status === 401) {
    // The API checks the token the UI server sends; the browser never has one.
    return "The API refused the UI's token (401)";
  }
  if (status === 404) {
    return "Not found (404)";
  }
  if (status === 409) {
    return "Already decided (409)";
  }
  if (status === 413) {
    return "Request too large (413)";
  }
  if (status === 422) {
    return typeof detail === "string" ? "Refused (422)" : "Invalid request (422)";
  }
  if (status === 502) {
    return "Mapping API unreachable (502)";
  }
  if (status >= 500) {
    return `Server error (${status})`;
  }
  return `Request failed (${status})`;
}

/** One validation issue as "where: what", e.g. "body.query: String should have ...". */
export function formatIssue(issue: ValidationIssue): string {
  const where = issue.loc.join(".");
  return where === "" ? issue.msg : `${where}: ${issue.msg}`;
}
