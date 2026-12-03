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
  apiToken,
  forwardToApi,
  hostnameOf,
} from "../lib/server/forward";
import { installFakeFetch, sentBody, sentHeaders, sentRequests } from "./fake-fetch";

const API = "http://api.test:9000";
// A made-up token, never a real one.
const TOKEN = "made-up-ui-test-token-0123456789-abcdefghij";

/** Point the forwarding at the fake API, with the made-up token. */
function useFakeApi(): void {
  vi.stubEnv("MAPPER_API_URL", API);
  vi.stubEnv("MAPPER_API_TOKEN", TOKEN);
}

/** Every value of an answer a browser would see: its status line, headers and body. */
async function visibleToBrowser(answer: Response): Promise<string> {
  const headers = [...answer.headers.entries()].map(([name, value]) => `${name}: ${value}`);
  return [answer.status, ...headers, await answer.text()].join("\n");
}

// The Host header a browser sends to this app (it listens on 127.0.0.1:3000).
const LOCAL_HOST = { host: "127.0.0.1:3000" };

/** A GET to this app, as a browser on this machine sends it. */
function localGet(headers: Record<string, string> = {}): Request {
  return new Request("http://ui.test/x", { headers: { ...LOCAL_HOST, ...headers } });
}

/** A POST to this app as its own pages send it: JSON, from the same origin. */
function jsonPost(body: string, headers: Record<string, string> = {}): Request {
  return new Request("http://ui.test/x", {
    method: "POST",
    body,
    headers: {
      ...LOCAL_HOST,
      "content-type": "application/json",
      "sec-fetch-site": "same-origin",
      ...headers,
    },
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

describe("apiToken", () => {
  test("reads MAPPER_API_TOKEN on each call, without spaces around it", () => {
    vi.stubEnv("MAPPER_API_TOKEN", ` ${TOKEN}\n`);
    expect(apiToken()).toBe(TOKEN);
  });

  test("is null when MAPPER_API_TOKEN is missing or blank", () => {
    vi.stubEnv("MAPPER_API_TOKEN", undefined);
    expect(apiToken()).toBeNull();
    vi.stubEnv("MAPPER_API_TOKEN", "   ");
    expect(apiToken()).toBeNull();
  });
});

describe("forwardToApi", () => {
  test("passes method, path and body on, and the API's status and body back", async () => {
    useFakeApi();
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
    useFakeApi();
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
    useFakeApi();
    const fake = installFakeFetch({
      [`POST ${API}/map`]: { status: 200, body: { status: "pending_review" } },
      [`GET ${API}/review`]: { status: 200, body: [] },
      [`POST ${API}/review/thread-1`]: { status: 200, body: {} },
      [`GET ${API}/topics/111-111`]: { status: 200, body: {} },
    });
    const post = (body: string) => jsonPost(body);

    await postMap(post('{"query": "q"}'));
    await getReview(localGet());
    await postReview(post('{"action": "reject"}'), {
      params: Promise.resolve({ threadId: "thread-1" }),
    });
    await getTopicRoute(localGet(), {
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
    for (const index of [0, 1, 2, 3]) {
      expect(sentHeaders(fake, index).get("authorization")).toBe(`Bearer ${TOKEN}`);
    }
    expect(sentHeaders(fake, 0).get("content-type")).toBe("application/json");
    expect(sentHeaders(fake, 1).get("content-type")).toBeNull();
  });
});

describe("the API token", () => {
  test("without MAPPER_API_TOKEN every route answers 500 and never calls the API", async () => {
    vi.stubEnv("MAPPER_API_URL", API);
    vi.stubEnv("MAPPER_API_TOKEN", undefined);
    const fake = installFakeFetch({});
    const log = vi.spyOn(console, "error").mockImplementation(() => {});

    const answers = [
      await postMap(jsonPost('{"query": "q"}')),
      await getReview(localGet()),
      await postReview(jsonPost('{"action": "reject"}'), {
        params: Promise.resolve({ threadId: "thread-1" }),
      }),
      await getTopicRoute(localGet(), {
        params: Promise.resolve({ creId: "111-111" }),
      }),
    ];

    for (const answer of answers) {
      expect(answer.status).toBe(500);
      expect(await answer.json()).toEqual({
        detail: "the UI server has no MAPPER_API_TOKEN (set it in ui/.env.local)",
      });
    }
    expect(sentRequests(fake)).toEqual([]);
    expect(log).toHaveBeenCalledTimes(4); // one line per refused request
    expect(log).toHaveBeenCalledWith(
      "MAPPER_API_TOKEN is not set: the UI server did not call the mapping API",
    );
  });

  test("a blank MAPPER_API_TOKEN counts as missing", async () => {
    vi.stubEnv("MAPPER_API_URL", API);
    vi.stubEnv("MAPPER_API_TOKEN", "  ");
    const fake = installFakeFetch({});
    vi.spyOn(console, "error").mockImplementation(() => {});

    expect((await forwardToApi("GET", "/review")).status).toBe(500);
    expect(sentRequests(fake)).toEqual([]);
  });

  test("the API's 401 is passed back as it is, so the page can say the token was refused", async () => {
    useFakeApi();
    installFakeFetch({
      [`GET ${API}/review`]: { status: 401, body: { detail: "missing or invalid API token" } },
    });

    const answer = await getReview(localGet());

    expect(answer.status).toBe(401);
    expect(await answer.json()).toEqual({ detail: "missing or invalid API token" });
  });

  test("the token never appears in an answer to the browser or in the server log", async () => {
    useFakeApi();
    const log = vi.spyOn(console, "error").mockImplementation(() => {});
    const seen: string[] = [];
    installFakeFetch({
      [`GET ${API}/review`]: { status: 200, body: [] },
      [`POST ${API}/map`]: { status: 401, body: { detail: "missing or invalid API token" } },
      [`GET ${API}/topics/111-111`]: { status: 500, body: "Internal Server Error" },
    });

    seen.push(await visibleToBrowser(await getReview(localGet())));
    seen.push(await visibleToBrowser(await postMap(jsonPost('{"query": "q"}'))));
    seen.push(
      await visibleToBrowser(
        await getTopicRoute(localGet(), {
          params: Promise.resolve({ creId: "111-111" }),
        }),
      ),
    );
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("fetch failed")));
    seen.push(await visibleToBrowser(await getReview(localGet()))); // the 502 path logs a line
    vi.stubEnv("MAPPER_API_TOKEN", "");
    seen.push(await visibleToBrowser(await getReview(localGet()))); // the 500 path logs a line

    expect(seen.map((text) => text.split("\n")[0])).toEqual(["200", "401", "500", "502", "500"]);
    for (const text of seen) {
      expect(text).not.toContain(TOKEN);
    }
    expect(log).toHaveBeenCalledTimes(2);
    for (const call of log.mock.calls) {
      expect(call.map(String).join(" ")).not.toContain(TOKEN);
    }
  });
});

describe("POST routes refuse what this app's own pages never send", () => {
  test("a body that is not declared JSON gets 415 and is not forwarded", async () => {
    useFakeApi();
    const fake = installFakeFetch({});
    const request = new Request("http://ui.test/x", {
      method: "POST",
      body: '{"query": "q"}',
      headers: { ...LOCAL_HOST, "content-type": "text/plain" },
    });

    const answer = await postMap(request);

    expect(answer.status).toBe(415);
    expect(sentRequests(fake)).toEqual([]);
  });

  test("a request another site's page sent gets 403 and is not forwarded", async () => {
    useFakeApi();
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
    useFakeApi();
    const fake = installFakeFetch({ [`POST ${API}/map`]: { status: 200, body: {} } });
    const request = new Request("http://ui.test/x", {
      method: "POST",
      body: '{"query": "q"}',
      headers: { ...LOCAL_HOST, "content-type": "application/json; charset=utf-8" },
    });

    expect((await postMap(request)).status).toBe(200);
    expect(sentRequests(fake)).toEqual([`POST ${API}/map`]);
  });

  test("a body larger than the API accepts gets 413 and is not forwarded", async () => {
    useFakeApi();
    const fake = installFakeFetch({});
    const big = JSON.stringify({ query: "x".repeat(MAX_BODY_BYTES) });

    const answer = await postMap(jsonPost(big));

    expect(answer.status).toBe(413);
    expect(sentRequests(fake)).toEqual([]);
  });

  test("a dot-segment id gets 404 without asking the API", async () => {
    useFakeApi();
    const fake = installFakeFetch({});

    const topic = await getTopicRoute(localGet(), {
      params: Promise.resolve({ creId: ".." }),
    });
    const review = await postReview(jsonPost('{"action": "reject"}'), {
      params: Promise.resolve({ threadId: "." }),
    });

    expect([topic.status, review.status]).toEqual([404, 404]);
    expect(sentRequests(fake)).toEqual([]);
  });
});

describe("every route refuses a request that names another host (DNS rebinding)", () => {
  test("hostnameOf drops the port and the case", () => {
    expect(hostnameOf("127.0.0.1:3000")).toBe("127.0.0.1");
    expect(hostnameOf("LocalHost")).toBe("localhost");
    expect(hostnameOf("[::1]:3000")).toBe("[::1]");
    expect(hostnameOf(null)).toBe("");
  });

  test("a foreign or missing Host gets 421 on all four routes; the API is not called", async () => {
    useFakeApi();
    const fake = installFakeFetch({});
    const threadParams = { params: Promise.resolve({ threadId: "thread-1" }) };
    const topicParams = { params: Promise.resolve({ creId: "111-111" }) };

    for (const host of ["attacker.example:3000", "127.0.0.1.attacker.example", ""]) {
      const answers = [
        await postMap(jsonPost('{"query": "q"}', { host })),
        await getReview(localGet({ host })),
        await postReview(jsonPost('{"action": "reject"}', { host }), threadParams),
        await getTopicRoute(localGet({ host }), topicParams),
      ];
      expect(answers.map((answer) => answer.status)).toEqual([421, 421, 421, 421]);
    }
    expect(sentRequests(fake)).toEqual([]);
  });

  test("localhost and [::1] are this machine too", async () => {
    useFakeApi();
    const fake = installFakeFetch({ [`GET ${API}/review`]: { status: 200, body: [] } });

    expect((await getReview(localGet({ host: "localhost:3000" }))).status).toBe(200);
    expect((await getReview(localGet({ host: "[::1]:3000" }))).status).toBe(200);
    expect(sentRequests(fake)).toEqual([`GET ${API}/review`, `GET ${API}/review`]);
  });
});
