import type { Metadata } from "next";
import { AboutView } from "../../components/about/AboutView";
import { loadFinalResults } from "../../lib/final-results";

export const metadata: Metadata = { title: "About" };

// Prerendered once, at build time: the numbers are read from results/test/ then, and the
// page makes no fetch and no API call. A missing or wrong result file fails the build.
export const dynamic = "force-static";

/** The About page: what the project does, how, and how well, from the final TEST run. */
export default function AboutPage() {
  return <AboutView results={loadFinalResults()} />;
}
