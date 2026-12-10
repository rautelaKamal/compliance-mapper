import type { Metadata } from "next";
import { MapControl } from "../components/MapControl";

export const metadata: Metadata = { title: "Map a control" };

/** Page 1, "Map a control": send one rule, see the suggested topics, review them. */
export default function MapPage() {
  return (
    <>
      <header className="page-header">
        <h1>Map a control</h1>
        <p className="page-lead">
          Write one security rule in plain English, see the OpenCRE topics it matches, then
          accept, reject or correct them.
        </p>
      </header>
      <MapControl />
    </>
  );
}
