// Unit tests of the pure helpers in lib/ and of callApi with a fake fetch.
import { describe, expect, test, vi } from "vitest";
import { NO_ANSWER, callApi, readErrorDetail } from "../lib/api-client";
import { describeApiError, errorTitle } from "../lib/api-errors";
import { actionLabel, formatConfidence, isWebLink, verdictLabel } from "../lib/format";
import { buildReviewDecision, type ReviewFormValues } from "../lib/review-request";
import { installFakeFetch } from "./fake-fetch";

/** Review-form values with sensible defaults, overridden per test. */
function values(overrides: Partial<ReviewFormValues>): ReviewFormValues {
  return { action: null, acceptIds: [], correctIds: [], reviewer: "rev-1", note: "", ...overrides };
}

describe("buildReviewDecision", () => {
  test("accept takes the ticked ids; reject none; correct the checked ids", () => {
    const base = { acceptIds: ["111-111"], correctIds: ["444-444"] };
    expect(buildReviewDecision(values({ ...base, action: "accept" }))).toEqual({
      ok: true,
      decision: { action: "accept", cre_ids: ["111-111"], reviewer: "rev-1", note: null },
    });
    expect(buildReviewDecision(values({ ...base, action: "reject" }))).toEqual({
      ok: true,
      decision: { action: "reject", cre_ids: [], reviewer: "rev-1", note: null },
    });
    expect(buildReviewDecision(values({ ...base, action: "correct" }))).toEqual({
      ok: true,
      decision: { action: "correct", cre_ids: ["444-444"], reviewer: "rev-1", note: null },
    });
  });

  test("trims the reviewer, keeps a non-blank note as typed, sends a blank note as null", () => {
    const built = buildReviewDecision(
      values({ action: "reject", reviewer: "  rev-1 ", note: " checked twice " }),
    );
    expect(built).toEqual({
      ok: true,
      decision: { action: "reject", cre_ids: [], reviewer: "rev-1", note: " checked twice " },
    });
    expect(buildReviewDecision(values({ action: "reject", note: "   " }))).toMatchObject({
      ok: true,
      decision: { note: null },
    });
  });

  test("reports what is missing", () => {
    expect(buildReviewDecision(values({ action: "reject", reviewer: " " }))).toEqual({
      ok: false,
      problem: "Enter the reviewer's name.",
    });
    expect(buildReviewDecision(values({}))).toEqual({
      ok: false,
      problem: "Choose accept, reject or correct.",
    });
    expect(buildReviewDecision(values({ action: "accept" }))).toEqual({
      ok: false,
      problem: "Tick at least one proposed topic to accept.",
    });
    expect(buildReviewDecision(values({ action: "correct" }))).toEqual({
      ok: false,
      problem: "Add at least one topic id and check it.",
    });
  });
});

describe("error text", () => {
  test("titles follow the status, and 422 tells a refusal from an invalid body", () => {
    expect(errorTitle(0, "x")).toBe("No answer");
    expect(errorTitle(401, "x")).toBe("The API refused the UI's token (401)");
    expect(errorTitle(404, "x")).toBe("Not found (404)");
    expect(errorTitle(409, "x")).toBe("Already decided (409)");
    expect(errorTitle(422, "x")).toBe("Refused (422)");
    expect(errorTitle(422, [])).toBe("Invalid request (422)");
    expect(errorTitle(500, "x")).toBe("Server error (500)");
    expect(errorTitle(418, "x")).toBe("Request failed (418)");
  });

  test("a validation list becomes one 'where: what' line per issue", () => {
    const text = describeApiError(422, [
      { loc: ["body", "query"], msg: "String should have at least 1 character" },
      { loc: [], msg: "no location" },
    ]);
    expect(text.lines).toEqual([
      "body.query: String should have at least 1 character",
      "no location",
    ]);
  });

  test("readErrorDetail reads a text detail, a list detail, and a non-JSON body", () => {
    expect(readErrorDetail('{"detail": "mapping x was already decided"}')).toBe(
      "mapping x was already decided",
    );
    expect(readErrorDetail('{"detail": [{"loc": ["body", 0], "msg": "bad", "type": "t"}]}')).toEqual([
      { loc: ["body", 0], msg: "bad" },
    ]);
    expect(readErrorDetail("Content Too Large")).toBe("Content Too Large");
    expect(readErrorDetail("")).toBe("(empty answer)");
  });
});

describe("callApi", () => {
  test("returns the parsed data on success and the detail on failure", async () => {
    installFakeFetch({
      "GET /api/ok": { status: 200, body: { status: "ok" } },
      "GET /api/missing": { status: 404, body: { detail: "nope" } },
    });
    expect(await callApi("/api/ok", { method: "GET" })).toEqual({ ok: true, data: { status: "ok" } });
    expect(await callApi("/api/missing", { method: "GET" })).toEqual({
      ok: false,
      status: 404,
      detail: "nope",
    });
  });

  test("a request with no answer becomes status 0", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    const result = await callApi("/api/map", { method: "POST" });
    expect(result).toMatchObject({ ok: false, status: NO_ANSWER });
  });
});

describe("format helpers", () => {
  test("verdicts, confidences and actions in words", () => {
    expect(verdictLabel("match")).toBe("match");
    expect(verdictLabel("no_match")).toBe("no match");
    expect(verdictLabel(null)).toBe("not judged");
    expect(formatConfidence(0.9)).toBe("0.90");
    expect(formatConfidence(null)).toBe("none");
    expect(actionLabel("auto_accept")).toBe("auto-accepted (no human review)");
    expect(actionLabel("correct")).toBe("correct");
  });

  test("only http(s) addresses count as web links", () => {
    expect(isWebLink("https://example.org/a")).toBe(true);
    expect(isWebLink("HTTP://example.org/a")).toBe(true);
    expect(isWebLink("javascript:alert(1)")).toBe(false);
    expect(isWebLink("/relative")).toBe(false);
  });
});
