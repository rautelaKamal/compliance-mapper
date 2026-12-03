// Vitest settings for the UI's unit tests (set up as in the Next.js Vitest guide).
// Tests run in jsdom, a browser stand-in, and never call a real server: every test replaces
// `fetch` with a fake (see tests/fake-fetch.ts).
import react from "@vitejs/plugin-react";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      // Next.js handles `import "server-only"` itself; under Vitest it becomes an empty
      // module, so lib/server/forward.ts can be tested.
      "server-only": fileURLToPath(new URL("./tests/stubs/server-only.ts", import.meta.url)),
    },
  },
  test: {
    environment: "jsdom",
    include: ["tests/**/*.test.{ts,tsx}"],
    setupFiles: ["./tests/setup.ts"],
  },
});
