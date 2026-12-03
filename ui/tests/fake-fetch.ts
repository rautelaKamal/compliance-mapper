// A fake `fetch` for tests: it answers from a fixed table and records every request, so no
// test ever reaches a real server.
import { vi } from "vitest";

// One canned answer: an HTTP status and a body (sent as JSON unless it is a string).
export type FakeReply = { status: number; body: unknown };

/**
 * Replace the global fetch with a fake that answers "<METHOD> <url>" from `replies`.
 * A request that is not in the table fails the test with a clear message.
 */
export function installFakeFetch(replies: Record<string, FakeReply>) {
  const fake = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const key = `${init?.method ?? "GET"} ${String(input)}`;
    const reply = replies[key];
    if (reply === undefined) {
      throw new Error(`unexpected request in a test: ${key}`);
    }
    const isText = typeof reply.body === "string";
    return new Response(isText ? (reply.body as string) : JSON.stringify(reply.body), {
      status: reply.status,
      headers: { "content-type": isText ? "text/plain" : "application/json" },
    });
  });
  vi.stubGlobal("fetch", fake);
  return fake;
}

/** The JSON body of the n-th request the fake received (0 = first). */
export function sentBody(fake: ReturnType<typeof installFakeFetch>, index: number): unknown {
  const init = fake.mock.calls[index]?.[1];
  return JSON.parse(String(init?.body));
}

/** The headers of the n-th request the fake received (0 = first); names are lower case. */
export function sentHeaders(fake: ReturnType<typeof installFakeFetch>, index: number): Headers {
  const init = fake.mock.calls[index]?.[1];
  return new Headers(init?.headers);
}

/** The "<METHOD> <url>" of every request the fake received, in order. */
export function sentRequests(fake: ReturnType<typeof installFakeFetch>): string[] {
  return fake.mock.calls.map(([input, init]) => `${init?.method ?? "GET"} ${String(input)}`);
}
