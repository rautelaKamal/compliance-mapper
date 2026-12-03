// Browser-side calls. The browser never talks to the mapping API directly: it calls this
// app's own route handlers under /api (app/api/...), which forward to the API on the server
// (lib/server/forward.ts). So the API needs no CORS settings and its address stays private.

import type {
  ErrorDetail,
  MapResponse,
  PendingReview,
  ReviewDecision,
  SavedDecision,
  TopicDetail,
  ValidationIssue,
} from "./api-types";

// A failed call: the HTTP status and the error's "detail". Status 0 means no answer at all.
export type ApiFailure = { ok: false; status: number; detail: ErrorDetail };

// The result of one call: the data, or the failure.
export type ApiResult<T> = { ok: true; data: T } | ApiFailure;

// The status used when the request got no answer (network error, server down).
export const NO_ANSWER = 0;

/** Send a rule to POST /map, which retrieves and verifies topics and queues the mapping. */
export function mapControl(query: string): Promise<ApiResult<MapResponse>> {
  return callApi<MapResponse>("/api/map", postJson({ query }));
}

/** Get the mappings waiting for review (GET /review), oldest first. */
export function listPending(): Promise<ApiResult<PendingReview[]>> {
  return callApi<PendingReview[]>("/api/review", { method: "GET" });
}

/** Save a reviewer's decision on one mapping (POST /review/{thread_id}). */
export function submitReview(
  threadId: string,
  decision: ReviewDecision,
): Promise<ApiResult<SavedDecision>> {
  return callApi<SavedDecision>(`/api/review/${encodeURIComponent(threadId)}`, postJson(decision));
}

/** Get one topic and the sections of standards experts linked to it (GET /topics/{cre_id}). */
export function getTopic(creId: string): Promise<ApiResult<TopicDetail>> {
  return callApi<TopicDetail>(`/api/topics/${encodeURIComponent(creId)}`, { method: "GET" });
}

/** Build the fetch options for a POST with a JSON body. */
function postJson(body: unknown): RequestInit {
  return {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  };
}

/**
 * Make one request and turn the answer into an ApiResult.
 *
 * A 2xx answer is parsed as JSON and trusted to have type T (the API's shapes are in
 * api-types.ts). Any other answer becomes a failure carrying the error's "detail", so the
 * page can show it. A request that gets no answer at all becomes a failure with status 0.
 */
export async function callApi<T>(path: string, init: RequestInit): Promise<ApiResult<T>> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    return { ok: false, status: NO_ANSWER, detail: "No answer from the UI server. Is it running?" };
  }
  const body = await response.text();
  if (!response.ok) {
    return { ok: false, status: response.status, detail: readErrorDetail(body) };
  }
  try {
    return { ok: true, data: JSON.parse(body) as T };
  } catch {
    return { ok: false, status: response.status, detail: "The answer was not valid JSON." };
  }
}

/**
 * Read the "detail" out of an error answer's body.
 *
 * The API sends {"detail": "<text>"} or, for an invalid body, {"detail": [<issues>]}
 * (FastAPI's validation list). A body that is not JSON (e.g. a plain-text 413) is returned
 * as text, so the reader still sees something useful.
 */
export function readErrorDetail(body: string): ErrorDetail {
  let parsed: unknown;
  try {
    parsed = JSON.parse(body);
  } catch {
    return body.trim() === "" ? "(empty answer)" : body.trim();
  }
  if (typeof parsed === "object" && parsed !== null && "detail" in parsed) {
    const detail: unknown = parsed.detail;
    if (typeof detail === "string") {
      return detail;
    }
    if (Array.isArray(detail)) {
      return detail.map(toValidationIssue);
    }
  }
  return body;
}

/** Keep the two fields the UI shows (where, and what is wrong) from one validation issue. */
function toValidationIssue(item: unknown): ValidationIssue {
  if (typeof item !== "object" || item === null) {
    return { loc: [], msg: String(item) };
  }
  const record = item as Record<string, unknown>;
  const loc = Array.isArray(record.loc)
    ? record.loc.filter((part) => typeof part === "string" || typeof part === "number")
    : [];
  const msg = typeof record.msg === "string" ? record.msg : JSON.stringify(item);
  return { loc, msg };
}
