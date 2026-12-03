import {
  apiPath,
  foreignHostAnswer,
  forwardToApi,
  notFoundAnswer,
} from "../../../../lib/server/forward";

// Ask the API on every request, never at build time.
export const dynamic = "force-dynamic";

/** GET /api/topics/{creId}: one topic and its linked sections, from GET /topics/{cre_id}. */
export async function GET(
  request: Request,
  { params }: { params: Promise<{ creId: string }> },
): Promise<Response> {
  const foreign = foreignHostAnswer(request);
  if (foreign !== null) {
    return foreign;
  }
  const { creId } = await params;
  const path = apiPath("/topics/", creId);
  return path === null ? notFoundAnswer() : forwardToApi("GET", path);
}
