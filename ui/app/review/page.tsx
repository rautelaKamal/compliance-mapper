import type { Metadata } from "next";
import { ReviewQueue } from "../../components/ReviewQueue";

export const metadata: Metadata = { title: "Review queue" };

/** Page 2, "Review queue": every mapping still waiting for a human decision. */
export default function ReviewPage() {
  return (
    <>
      <h1>Review queue</h1>
      <p>
        Mappings waiting for a human decision, oldest first. Each one is an unreviewed
        suggestion until a reviewer decides.
      </p>
      <ReviewQueue />
    </>
  );
}
