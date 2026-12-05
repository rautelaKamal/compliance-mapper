import type { NextConfig } from "next";

// Next.js settings for the review UI. Two changes from the defaults: do not send the
// "X-Powered-By: Next.js" header, which tells a visitor nothing useful, and do not write
// AGENTS.md (below).
const nextConfig: NextConfig = {
  poweredByHeader: false,
  // `next dev` would write ui/AGENTS.md on each start; generated, it does not belong in the repo.
  agentRules: false,
};

export default nextConfig;
