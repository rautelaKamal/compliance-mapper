import type { NextConfig } from "next";

// Next.js settings for the review UI. The only change from the defaults: do not send the
// "X-Powered-By: Next.js" header, which tells a visitor nothing useful.
const nextConfig: NextConfig = {
  poweredByHeader: false,
};

export default nextConfig;
