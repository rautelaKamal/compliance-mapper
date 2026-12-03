import { forwardToApi } from "../../../lib/server/forward";

// Ask the API on every request: the queue changes all the time, so it must never be cached
// or fetched once at build time.
export const dynamic = "force-dynamic";

/** GET /api/review: the mappings waiting for review, from the API's GET /review. */
export async function GET(): Promise<Response> {
  return forwardToApi("GET", "/review");
}
