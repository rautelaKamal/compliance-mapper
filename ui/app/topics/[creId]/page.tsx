import type { Metadata } from "next";
import { TopicDetailView } from "../../../components/TopicDetailView";

export const metadata: Metadata = { title: "Topic" };

type Props = { params: Promise<{ creId: string }> };

/** One topic on its own page (/topics/{cre_id}), e.g. a parent topic opened from a detail. */
export default async function TopicPage({ params }: Props) {
  const { creId } = await params;
  return (
    <>
      <h1>Topic {creId}</h1>
      <TopicDetailView key={creId} creId={creId} headingLevel={2} />
    </>
  );
}
