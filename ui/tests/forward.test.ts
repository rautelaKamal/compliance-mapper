// @vitest-environment node
// Tests of the server-side forwarding (lib/server/forward.ts) and the /api route handlers.
// The mapping API is a fake fetch: no test reaches a real server.
import { describe, expect, test, vi } from "vitest";
import { POST as postMap } from "../app/api/map/route";
import { GET as getReview } from "../app/api/review/route";
import { POST as postReview } from "../app/api/review/[threadId]/route";
import { GET as getTopicRoute } from "../app/api/topics/[creId]/route";
import {
  DEFAULT_API_URL,
  MAX_BODY_BYTES,
  apiBaseUrl,
  apiPath,
  forwardToApi,
} from "../lib/server/forward";
import { installFakeFetch, sentBody, sentRequests } from "./fake-fetch";

const API = "http://api.test:9000";

/** A POST to this app as its own pages send it: JSON, from the same origin. */
function jsonPost(body: string, headers: Record<string, string> = {}): Request {
  return new Request("http://ui.test/x", {
    method: "POST",
    body,
    headers: { "content-type": "application/json", "sec-fetch-site": "same-origin", ...headers },
  });
}

test("runs in Node, like the server code it tests (no browser globals)", () => {
  expect(typeof window).toBe("undefined");
});

describe("apiBaseUrl", () => {
  test("defaults to the API's own default address", () => {
    vi.stubEnv("MAPPER_API_URL", "");
    expect(apiBaseUrl()).toBe(DEFAULT_API_URL);
    expect(DEFAULT_API_URL).toBe("http://127.0.0.1:8000");
  });

  test("uses MAPPER_API_URL without trailing slashes", () => {
    vi.stubEnv("MAPPER_API_URL", `${API}//`);
    expect(apiBaseUrl()).toBe(API);
  });
});

describe("forwardToApi", () => {
  test("passes method, path and body on, and the API's status and body back", async () => {
    vi.stubEnv("MAPPER_API_URL", API);
    const fake = installFakeFetch({
      [`POST ${API}/review/thread-1`]: {
        status: 409,
        body: { detail: "mapping thread-1 was already decided" },
      },
    });

    const answer = await forwardToApi("POST", "/review/thread-1", '{"action": "reject"}');

    expect(sentRequests(fake)).toEqual([`POST ${API}/review/thread-1`]);
    expect(sentBody(fake, 0)).toEqual({ action: "reject" });
    expect(answer.status).toBe(409);
    expect(await answer.json()).toEqual({ detail: "mapping thread-1 was already decided" });
  });

  test("answers 502 with a JSON detail, not the API's address, when the API is down", async () => {
    vi.stubEnv("MAPPER_API_URL", API);
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("fetch failed")));
    const log = vi.spyOn(console, "error").mockImplementation(() => {});

    const answer = await forwardToApi("GET", "/review");

    expect(answer.status).toBe(502);
    expect(await answer.json()).toEqual({ detail: "could not reach the mapping API" });
    expect(log).toHaveBeenCalledWith(`could not reach the mapping API at ${API}/review`);
  });

  test("apiPath keeps an id as one path segment", () => {
    expect(apiPath("/topics/", "111-111")).toBe("/topics/111-111");
    expect(apiPath("/review/", "a/b c")).toBe("/review/a%2Fb%20c");
    expect(apiPath("/topics/", "...")).toBe("/topics/...");
  });

  test("apiPath refuses the dot segments that fetch would resolve away", () => {
    expect(apiPath("/topics/", ".")).toBeNull();
    expect(apiPath("/review/", "..")).toBeNull();
  });
});

describe("route handlers", () => {
  test("each /api route calls the matching API endpoint", async () => {
    vi.stubEnv("MAPPER_API_URL", API);
    const fake = installFakeFetch({
      [`POST ${API}/map`]: { status: 200, body: { status: "pending_review" } },
      [`GET ${API}/review`]: { status: 200, body: [] },
      [`POST ${API}/review/thread-1`]: { status: 200, body: {} },
      [`GET ${API}/topics/111-111`]: { status: 200, body: {} },
    });
    const post = (body: string) => jsonPost(body);

    await postMap(post('{"query": "q"}'));
    await getReview();
    await postReview(post('{"action": "reject"}'), {
      params: Promise.resolve({ threadId: "thread-1" }),
    });
    await getTopicRoute(new Request("http://ui.test/x"), {
      params: Promise.resolve({ creId: "111-111" }),
    });

    expect(sentRequests(fake)).toEqual([
      `POST ${API}/map`,
      `GET ${API}/review`,
      `POST ${API}/review/thread-1`,
      `GET ${API}/topics/111-111`,
    ]);
    expect(sentBody(fake, 0)).toEqual({ query: "q" });
    expect(sentBody(fake, 2)).toEqual({ action: "reject" });
  });
});

describe("POST routes refuse what this app's own pages never send", () => {
  test("a body that is not declared JSON gets 415 and is not forwarded", async () => {
    vi.stubEnv("MAPPER_API_URL", API);
    const fake = installFakeFetch({});
    const request = new Request("http://ui.test/x", {
      method: "POST",
      body: '{"query": "q"}',
      headers: { "content-type": "text/plain" },
    });

    const answer = await postMap(request);

    expect(answer.status).toBe(415);
    expect(sentRequests(fake)).toEqual([]);
  });

  test("a request another site's page sent gets 403 and is not forwarded", async () => {
    vi.stubEnv("MAPPER_API_URL", API);
    const fake = installFakeFetch({});
    const params = { params: Promise.resolve({ threadId: "thread-1" }) };

    const map = await postMap(jsonPost('{"query": "q"}', { "sec-fetch-site": "cross-site" }));
    const review = await postReview(
      jsonPost('{"action": "reject"}', { "sec-fetch-site": "same-site" }),
      params,
    );

    expect([map.status, review.status]).toEqual([403, 403]);
    expect(sentRequests(fake)).toEqual([]);
  });

  test("a request without Sec-Fetch-Site (not a browser) is forwarded", async () => {
    vi.stubEnv("MAPPER_API_URL", API);
    const fake = installFakeFetch({ [`POST ${API}/map`]: { status: 200, body: {} } });
    const request = new Request("http://ui.test/x", {
      method: "POST",
      body: '{"query": "q"}',
      headers: { "content-type": "application/json; charset=utf-8" },
    });

    expect((await postMap(request)).status).toBe(200);
    expect(sentRequests(fake)).toEqual([`POST ${API}/map`]);
  });

  test("a body larger than the API accepts gets 413 and is not forwarded", async () => {
    vi.stubEnv("MAPPER_API_URL", API);
    const fake = installFakeFetch({});
    const big = JSON.stringify({ query: "x".repeat(MAX_BODY_BYTES) });

    const answer = await postMap(jsonPost(big));

    expect(answer.status).toBe(413);
    expect(sentRequests(fake)).toEqual([]);
  });

  test("a dot-segment id gets 404 without asking the API", async () => {
    vi.stubEnv("MAPPER_API_URL", API);
    const fake = installFakeFetch({});

    const topic = await getTopicRoute(new Request("http://ui.test/x"), {
      params: Promise.resolve({ creId: ".." }),
    });
    const review = await postReview(jsonPost('{"action": "reject"}'), {
      params: Promise.resolve({ threadId: "." }),
    });

    expect([topic.status, review.status]).toEqual([404, 404]);
    expect(sentRequests(fake)).toEqual([]);
  });
});
