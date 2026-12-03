import {
  apiPath,
  foreignHostAnswer,
  forwardToApi,
  notFoundAnswer,
  readJsonPost,
} from "../../../../lib/server/forward";

/** POST /api/review/{threadId}: forward a reviewer's decision to POST /review/{thread_id}. */
export async function POST(
  request: Request,
  { params }: { params: Promise<{ threadId: string }> },
): Promise<Response> {
  const foreign = foreignHostAnswer(request);
  if (foreign !== null) {
    return foreign;
  }
  const { threadId } = await params;
  const path = apiPath("/review/", threadId);
  if (path === null) {
    return notFoundAnswer();
  }
  const read = await readJsonPost(request);
  if ("refused" in read) {
    return read.refused;
  }
  return forwardToApi("POST", path, read.body);
}
