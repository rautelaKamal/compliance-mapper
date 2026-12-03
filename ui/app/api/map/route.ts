import { forwardToApi, readJsonPost } from "../../../lib/server/forward";

/** POST /api/map: forward the rule to the mapping API's POST /map and return its answer. */
export async function POST(request: Request): Promise<Response> {
  const read = await readJsonPost(request);
  if ("refused" in read) {
    return read.refused;
  }
  return forwardToApi("POST", "/map", read.body);
}
