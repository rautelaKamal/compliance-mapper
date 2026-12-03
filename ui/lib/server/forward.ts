// Server-side forwarding from this app's /api route handlers to the mapping API.
//
// The FastAPI app has no CORS settings, so a browser page on another origin cannot call it.
// Instead the browser calls this Next.js app (same origin), and these functions, which run
// only on the server, send the request on to the API and hand its answer back unchanged.
// They add the API token (MAPPER_API_TOKEN) to every forwarded request; the browser never
// sees it. "server-only" makes the build fail if a browser component ever imports this file.
import "server-only";

// Where the API listens when MAPPER_API_URL is not set: the default of
// `python -m compliance_mapper.api` (docs/API.md).
export const DEFAULT_API_URL = "http://127.0.0.1:8000";

/**
 * The mapping API's base URL, without a trailing slash.
 *
 * It comes from the server-only environment variable MAPPER_API_URL. The name has no
 * NEXT_PUBLIC_ prefix, so Next.js never puts its value into code sent to the browser.
 */
export function apiBaseUrl(): string {
  const configured = process.env.MAPPER_API_URL?.trim() ?? "";
  const base = configured === "" ? DEFAULT_API_URL : configured;
  return base.replace(/\/+$/, "");
}

/**
 * The mapping API's bearer token, or null when it is not set (missing or blank).
 *
 * It comes from the server-only environment variable MAPPER_API_TOKEN (ui/.env.local) and
 * must equal the API's MAPPER_API_TOKEN (docs/API.md, "Authentication"). Like
 * MAPPER_API_URL it has no NEXT_PUBLIC_ prefix, so Next.js never puts it into browser code,
 * and it is read on every request. It is never logged and never put in an answer.
 */
export function apiToken(): string | null {
  const token = process.env.MAPPER_API_TOKEN?.trim() ?? "";
  return token === "" ? null : token;
}

// What the browser is told when this server has no token: where to set it, never a value.
export const NO_TOKEN_DETAIL = "the UI server has no MAPPER_API_TOKEN (set it in ui/.env.local)";

/**
 * An API path made of a fixed prefix and one id, encoded so the id stays one path segment;
 * null for the ids "." and "..".
 *
 * encodeURIComponent leaves dots as they are, and fetch resolves "." and ".." segments, so
 * "/topics/.." would reach the API's root instead of a topic. No real id is only dots, so
 * the routes answer 404 for those without asking the API.
 */
export function apiPath(prefix: "/review/" | "/topics/", id: string): string | null {
  if (id === "." || id === "..") {
    return null;
  }
  return `${prefix}${encodeURIComponent(id)}`;
}

// The host names this UI answers to. It listens on 127.0.0.1 only (the dev and start
// scripts in package.json), so a browser reaches it as 127.0.0.1, localhost or [::1]. A
// request naming any other host comes from a page that pointed its own domain at this
// machine (DNS rebinding): the browser treats that page as same-origin, so Sec-Fetch-Site
// does not stop it, and without this check it could map, read the queue and save
// decisions through these routes, which add the API token.
const LOCAL_HOSTNAMES = new Set(["127.0.0.1", "localhost", "[::1]"]);

/** The host name of a Host header, lower case and without its port ("" if there is none). */
export function hostnameOf(host: string | null): string {
  return (host ?? "").trim().toLowerCase().replace(/:\d+$/, "");
}

/** A 421 answer if the request names a host other than this machine, else null. */
export function foreignHostAnswer(request: Request): Response | null {
  if (LOCAL_HOSTNAMES.has(hostnameOf(request.headers.get("host")))) {
    return null;
  }
  const detail = "this UI answers only on 127.0.0.1, localhost or [::1]";
  return Response.json({ detail }, { status: 421 });
}

/** The 404 a route gives for an id that cannot be one path segment (see apiPath). */
export function notFoundAnswer(): Response {
  return Response.json({ detail: "Not Found" }, { status: 404 });
}

// Largest request body passed on, in bytes: the API's own limit (MAX_BODY_BYTES in
// compliance_mapper/api.py), so a bigger body is refused here before it is read.
export const MAX_BODY_BYTES = 64 * 1024;

/**
 * Read the body of a POST from the browser, or the error answer that refuses it.
 *
 * POST /map spends LLM quota and adds a review item, and POST /review saves a decision, so
 * a page on another site must not be able to send them through this app. Two checks:
 * - The body must be declared JSON (else 415). A page on another site can only send JSON
 *   after a CORS preflight, which this app never allows, and an HTML form cannot send it.
 * - Sec-Fetch-Site, set by the browser itself, must not name another site (else 403).
 * The body must also fit the API's limit (else 413), checked from Content-Length before
 * reading and again after.
 */
export async function readJsonPost(
  request: Request,
): Promise<{ body: string } | { refused: Response }> {
  const contentType = request.headers.get("content-type") ?? "";
  if (contentType.split(";")[0].trim().toLowerCase() !== "application/json") {
    const detail = "the request body must be JSON (content-type: application/json)";
    return { refused: Response.json({ detail }, { status: 415 }) };
  }
  const site = request.headers.get("sec-fetch-site");
  if (site !== null && site !== "same-origin") {
    const detail = "requests from other sites are not accepted";
    return { refused: Response.json({ detail }, { status: 403 }) };
  }
  const tooLarge = () =>
    Response.json(
      { detail: `the request body is larger than ${MAX_BODY_BYTES} bytes` },
      { status: 413 },
    );
  if (Number(request.headers.get("content-length") ?? "0") > MAX_BODY_BYTES) {
    return { refused: tooLarge() };
  }
  const body = await request.text();
  if (new TextEncoder().encode(body).length > MAX_BODY_BYTES) {
    return { refused: tooLarge() };
  }
  return { body };
}

/**
 * Send one request to the mapping API, with the API token, and return its answer: same
 * status, same body, same content type, so the browser sees the API's own error details
 * (401, 404, 409, 422, ...).
 *
 * Without a token (MAPPER_API_TOKEN not set) the API is not called: the answer is a 500
 * that says where to set it, and the server log gets one line without any value. If the
 * API cannot be reached at all, the answer is a 502 with a JSON detail. The API's address
 * goes to the server log only, not to the browser. The token goes only to the API.
 */
export async function forwardToApi(
  method: "GET" | "POST",
  path: string,
  body?: string,
): Promise<Response> {
  const token = apiToken();
  if (token === null) {
    console.error("MAPPER_API_TOKEN is not set: the UI server did not call the mapping API");
    return Response.json({ detail: NO_TOKEN_DETAIL }, { status: 500 });
  }
  const url = `${apiBaseUrl()}${path}`;
  const headers: Record<string, string> = { authorization: `Bearer ${token}` };
  const init: RequestInit = { method, cache: "no-store", headers };
  if (body !== undefined) {
    init.body = body;
    headers["content-type"] = "application/json";
  }
  let answer: Response;
  try {
    answer = await fetch(url, init);
  } catch {
    console.error(`could not reach the mapping API at ${url}`);
    return Response.json({ detail: "could not reach the mapping API" }, { status: 502 });
  }
  return new Response(await answer.text(), {
    status: answer.status,
    headers: { "content-type": answer.headers.get("content-type") ?? "text/plain" },
  });
}
