import type { Metadata } from "next";
import { MapControl } from "../components/MapControl";

export const metadata: Metadata = { title: "Map a control" };

/** Page 1, "Map a control": send one rule, see the suggested topics, review them. */
export default function MapPage() {
  return (
    <>
      <h1>Map a control</h1>
      <p>
        Write one security rule in plain English. The service suggests matching OpenCRE topics;
        a reviewer then accepts, rejects or corrects the suggestion.
      </p>
      <MapControl />
    </>
  );
}
