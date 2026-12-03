// Runs before every test file. Testing Library only cleans up the page by itself when the
// test runner exposes a global afterEach, which Vitest does not do by default, so it is done
// here; every fake fetch and spy is undone after each test as well.
import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});
