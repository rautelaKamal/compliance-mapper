// @vitest-environment node
// The 502 fix in lib/server/forward.ts (owner, 2026-12-10): every request to the API closes
// its connection after the answer, and a GET whose connection broke before any answer is
// tried exactly once more. A POST is never sent twice. The API is a fake fetch.
import { describe, expect, test, vi } from "vitest";
import { GET as getTopicRoute } from "../app/api/topics/[creId]/route";
import { POST as postMap } from "../app/api/map/route";
import { forwardToApi, isConnectionReset } from "../lib/server/forward";

const API = "http://api.test:9000";
// A made-up token, never a real one.
const TOKEN = "made-up-ui-test-token-0123456789-abcdefghij";
// The Host header of a request from this machine (the routes' host check needs it).
const LOCAL_HOST = { host: "127.0.0.1:3000" };

/** Point the forwarding at the fake API, with the made-up token, and silence its log. */
function useFakeApi() {
  vi.stubEnv("MAPPER_API_URL", API);
  vi.stubEnv("MAPPER_API_TOKEN", TOKEN);
  return vi.spyOn(console, "error").mockImplementation(() => {});
}

/** What Node's fetch throws when the API's side resets a connection before any answer. */
function resetError(code = "ECONNRESET"): TypeError {
  const socketError = Object.assign(new Error("read ECONNRESET"), { code });
  return new TypeError("fetch failed", { cause: socketError });
}

/** What undici throws for a kept-alive connection the API had already closed. */
function closedKeepAliveError(): TypeError {
  const socketError = Object.assign(new Error("other side closed"), { code: "UND_ERR_SOCKET" });
  return new TypeError("fetch failed", { cause: socketError });
}

/** A fake API answer with a JSON body. */
function jsonAnswer(status: number, body: unknown): Response {
  return Response.json(body, { status });
}

describe("isConnectionReset", () => {
  test("is true for a reset, a closed keep-alive connection and a socket hang up", () => {
    expect(isConnectionReset(resetError())).toBe(true);
    expect(isConnectionReset(resetError("EPIPE"))).toBe(true);
    expect(isConnectionReset(closedKeepAliveError())).toBe(true);
    expect(isConnectionReset(new TypeError("fetch failed", { cause: new Error("socket hang up") }))).toBe(true);
  });

  test("is false for a refused connection, a bare failure and things that are not errors", () => {
    const refused = Object.assign(new Error("connect ECONNREFUSED"), { code: "ECONNREFUSED" });
    expect(isConnectionReset(new TypeError("fetch failed", { cause: refused }))).toBe(false);
    expect(isConnectionReset(new TypeError("fetch failed"))).toBe(false);
    expect(isConnectionReset("ECONNRESET")).toBe(false);
    expect(isConnectionReset(null)).toBe(false);
  });
});

describe("forwardToApi after a broken connection", () => {
  test("a GET whose connection was reset is tried once more, and the second answer is used", async () => {
    const log = useFakeApi();
    const fetchMock = vi
      .fn()
      .mockRejectedValueOnce(resetError())
      .mockResolvedValueOnce(jsonAnswer(200, { cre_id: "111-111" }));
    vi.stubGlobal("fetch", fetchMock);

    const answer = await forwardToApi("GET", "/topics/111-111");

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(fetchMock.mock.calls.map((call) => call[0])).toEqual([
      `${API}/topics/111-111`,
      `${API}/topics/111-111`,
    ]);
    expect(answer.status).toBe(200);
    expect(await answer.json()).toEqual({ cre_id: "111-111" });
    // The retry is logged, without the token.
    expect(log.mock.calls.flat().join(" ")).toContain("once more");
    expect(log.mock.calls.flat().join(" ")).not.toContain(TOKEN);
  });

  test("a GET on a closed kept-alive connection, through its /api route, is tried once more", async () => {
    useFakeApi();
    const fetchMock = vi
      .fn()
      .mockRejectedValueOnce(closedKeepAliveError())
      .mockResolvedValueOnce(jsonAnswer(200, { cre_id: "111-111" }));
    vi.stubGlobal("fetch", fetchMock);
    const request = new Request("http://127.0.0.1:3000/api/topics/111-111", { headers: LOCAL_HOST });

    const answer = await getTopicRoute(request, { params: Promise.resolve({ creId: "111-111" }) });

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(answer.status).toBe(200);
  });

  test("a second failure is returned as it is: the same 502, after exactly two tries", async () => {
    useFakeApi();
    const fetchMock = vi.fn().mockRejectedValue(resetError());
    vi.stubGlobal("fetch", fetchMock);

    const answer = await forwardToApi("GET", "/review");

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(answer.status).toBe(502);
    expect(await answer.json()).toEqual({ detail: "could not reach the mapping API" });
  });

  test("a POST is never sent twice, even after a reset (POST /map spends LLM quota)", async () => {
    useFakeApi();
    const fetchMock = vi.fn().mockRejectedValue(resetError());
    vi.stubGlobal("fetch", fetchMock);

    const answer = await forwardToApi("POST", "/map", '{"query": "q"}');

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(answer.status).toBe(502);
  });

  test("a POST through the /api/map route is sent once after a reset, too", async () => {
    useFakeApi();
    const fetchMock = vi.fn().mockRejectedValue(closedKeepAliveError());
    vi.stubGlobal("fetch", fetchMock);
    const request = new Request("http://127.0.0.1:3000/api/map", {
      method: "POST",
      headers: { ...LOCAL_HOST, "content-type": "application/json" },
      body: JSON.stringify({ query: "q" }),
    });

    const answer = await postMap(request);

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(answer.status).toBe(502);
  });

  test("a GET that fails in another way (the API is down) is not retried", async () => {
    useFakeApi();
    const refused = Object.assign(new Error("connect ECONNREFUSED"), { code: "ECONNREFUSED" });
    const fetchMock = vi.fn().mockRejectedValue(new TypeError("fetch failed", { cause: refused }));
    vi.stubGlobal("fetch", fetchMock);

    const answer = await forwardToApi("GET", "/review");

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(answer.status).toBe(502);
  });
});

describe("no kept-alive connection to the API", () => {
  test("every forwarded request asks for its connection to be closed after the answer", async () => {
    useFakeApi();
    // A new answer each call: a Response body can be read only once.
    const fetchMock = vi.fn().mockImplementation(async () => jsonAnswer(200, []));
    vi.stubGlobal("fetch", fetchMock);

    await forwardToApi("GET", "/review");
    await forwardToApi("POST", "/map", '{"query": "q"}');

    for (const [, init] of fetchMock.mock.calls) {
      const headers = new Headers((init as RequestInit).headers);
      expect(headers.get("connection")).toBe("close");
      expect(headers.get("authorization")).toBe(`Bearer ${TOKEN}`);
    }
  });
});
