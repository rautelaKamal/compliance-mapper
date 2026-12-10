import type { Metadata } from "next";
import { TopicDetailView } from "../../../components/TopicDetailView";

export const metadata: Metadata = { title: "Topic" };

type Props = { params: Promise<{ creId: string }> };

/**
 * One topic on its own page (/topics/{cre_id}), e.g. a parent topic opened from a detail:
 * a page header, then the topic, which TopicDetailView loads in the browser.
 */
export default async function TopicPage({ params }: Props) {
  const { creId } = await params;
  return (
    <>
      <div className="page-header">
        <h1>Topic {creId}</h1>
        <p className="page-lead">
          One OpenCRE topic and the sections of standards that experts linked to it.
        </p>
      </div>
      <TopicDetailView key={creId} creId={creId} headingLevel={2} />
    </>
  );
}
