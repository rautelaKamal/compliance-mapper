// Dark mode: the pure helpers in lib/theme.ts, the head script that sets the theme before
// the first paint, and the top bar's ThemeToggle (choices, memory, following the system,
// and hydrating without a mismatch).
import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactNode } from "react";
import { hydrateRoot, type Root } from "react-dom/client";
import { renderToString } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { ThemeToggle } from "../components/shell/ThemeToggle";
import {
  DARK_QUERY,
  readPreference,
  resolveTheme,
  THEME_SCRIPT,
  THEME_STORAGE_KEY,
  writePreference,
  type PreferenceStorage,
  type ThemePreference,
} from "../lib/theme";

/** A storage holding `value` under the theme key (or nothing when it is null). */
function storageWith(value: string | null): PreferenceStorage {
  const items = new Map<string, string>();
  if (value !== null) {
    items.set(THEME_STORAGE_KEY, value);
  }
  return {
    getItem: (key) => items.get(key) ?? null,
    setItem: (key, next) => {
      items.set(key, next);
    },
  };
}

/** A storage that throws on every call, as a browser does when it blocks site data. */
const THROWING_STORAGE: PreferenceStorage = {
  getItem: () => {
    throw new Error("SecurityError");
  },
  setItem: () => {
    throw new Error("QuotaExceededError");
  },
};

/**
 * A stand-in for window.matchMedia("(prefers-color-scheme: dark)"): `setDark` flips the
 * operating system's theme and tells every listener, as a browser does.
 */
function fakeSystemTheme(dark: boolean) {
  const listeners = new Set<(event: MediaQueryListEvent) => void>();
  const query = {
    matches: dark,
    media: DARK_QUERY,
    addEventListener: (_type: string, listener: (event: MediaQueryListEvent) => void) => {
      listeners.add(listener);
    },
    removeEventListener: (_type: string, listener: (event: MediaQueryListEvent) => void) => {
      listeners.delete(listener);
    },
  };
  const matchMedia = vi.fn((media: string) => {
    expect(media).toBe(DARK_QUERY);
    return query as unknown as MediaQueryList;
  });
  return {
    matchMedia,
    listenerCount: () => listeners.size,
    setDark(next: boolean) {
      query.matches = next;
      for (const listener of listeners) {
        listener({ matches: next } as MediaQueryListEvent);
      }
    },
  };
}

/** The theme the page shows now, as the stylesheet reads it. */
function shownTheme(): string | undefined {
  return document.documentElement.dataset.theme;
}

/** The toggle's three buttons by name, and which one is pressed. */
function pressed(): string[] {
  return ["System", "Light", "Dark"].filter(
    (name) => screen.getByRole("button", { name }).getAttribute("aria-pressed") === "true",
  );
}

beforeEach(() => {
  window.localStorage.clear();
  delete document.documentElement.dataset.theme;
});

describe("readPreference", () => {
  test.each(["system", "light", "dark"] as const)("returns a stored %s", (value) => {
    expect(readPreference(storageWith(value))).toBe(value);
  });

  test.each([
    ["nothing stored", storageWith(null)],
    ["an unknown value", storageWith("blue")],
    ["a storage that throws", THROWING_STORAGE],
    ["no storage at all", null],
  ])("gives system for %s", (_case, storage) => {
    expect(readPreference(storage)).toBe("system");
  });
});

describe("writePreference", () => {
  test("stores the value under the theme key", () => {
    const storage = storageWith(null);
    writePreference(storage, "dark");
    expect(storage.getItem(THEME_STORAGE_KEY)).toBe("dark");
  });

  test("ignores a storage that throws, and no storage at all", () => {
    expect(() => writePreference(THROWING_STORAGE, "light")).not.toThrow();
    expect(() => writePreference(null, "light")).not.toThrow();
  });
});

describe("resolveTheme", () => {
  test.each([
    ["system", false, "light"],
    ["system", true, "dark"],
    ["light", false, "light"],
    ["light", true, "light"],
    ["dark", false, "dark"],
    ["dark", true, "dark"],
  ] as const)("%s with a dark system %s shows %s", (preference, systemDark, theme) => {
    expect(resolveTheme(preference, systemDark)).toBe(theme);
  });
});

describe("THEME_SCRIPT, the head script", () => {
  /**
   * Runs the script as the browser would, against a fake window (its localStorage and
   * matchMedia) and a fake document, and returns the data-theme it set.
   */
  function runScript(storage: PreferenceStorage, systemDark: boolean | "throws"): string {
    const fakeWindow = {
      localStorage: storage,
      matchMedia: (media: string) => {
        if (systemDark === "throws") {
          throw new Error("no matchMedia");
        }
        expect(media).toBe(DARK_QUERY);
        return { matches: systemDark };
      },
    };
    const fakeDocument = { documentElement: { dataset: {} as Record<string, string> } };
    new Function("window", "document", THEME_SCRIPT)(fakeWindow, fakeDocument);
    return fakeDocument.documentElement.dataset.theme;
  }

  test.each([
    ["stored dark, light system", storageWith("dark"), false, "dark"],
    ["stored light, dark system", storageWith("light"), true, "light"],
    ["stored system, dark system", storageWith("system"), true, "dark"],
    ["stored system, light system", storageWith("system"), false, "light"],
    ["nothing stored, dark system", storageWith(null), true, "dark"],
    ["nothing stored, light system", storageWith(null), false, "light"],
    ["an unknown value, dark system", storageWith("blue"), true, "dark"],
    ["a storage that throws, dark system", THROWING_STORAGE, true, "dark"],
    ["nothing stored, no matchMedia", storageWith(null), "throws", "light"],
  ] as const)("%s sets data-theme=%s", (_case, storage, systemDark, theme) => {
    expect(runScript(storage, systemDark)).toBe(theme);
  });
});

describe("ThemeToggle", () => {
  test("is a group named Theme with three buttons, System pressed when nothing is stored", () => {
    vi.stubGlobal("matchMedia", fakeSystemTheme(false).matchMedia);
    render(<ThemeToggle />);

    expect(screen.getByRole("group", { name: "Theme" })).toBeTruthy();
    expect(pressed()).toEqual(["System"]);
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBeNull();
  });

  test("Dark, Light and System each set data-theme, store the choice and press their button", async () => {
    const user = userEvent.setup();
    vi.stubGlobal("matchMedia", fakeSystemTheme(true).matchMedia);
    render(<ThemeToggle />);

    const cases: [string, ThemePreference, string][] = [
      ["Dark", "dark", "dark"],
      ["Light", "light", "light"],
      // System follows the (fake) operating system, which is dark here.
      ["System", "system", "dark"],
    ];
    for (const [name, stored, theme] of cases) {
      await user.click(screen.getByRole("button", { name }));
      expect(shownTheme()).toBe(theme);
      expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe(stored);
      expect(pressed()).toEqual([name]);
    }
  });

  test("a stored dark preference shows Dark as pressed after mount", () => {
    vi.stubGlobal("matchMedia", fakeSystemTheme(false).matchMedia);
    window.localStorage.setItem(THEME_STORAGE_KEY, "dark");
    render(<ThemeToggle />);

    expect(pressed()).toEqual(["Dark"]);
  });

  test("while System is chosen it follows the operating system, and stops when left", async () => {
    const user = userEvent.setup();
    const system = fakeSystemTheme(false);
    vi.stubGlobal("matchMedia", system.matchMedia);
    render(<ThemeToggle />);
    expect(system.listenerCount()).toBe(1);

    system.setDark(true);
    expect(shownTheme()).toBe("dark");
    system.setDark(false);
    expect(shownTheme()).toBe("light");

    // Leaving System removes the listener: the system's switch no longer changes the page.
    await user.click(screen.getByRole("button", { name: "Dark" }));
    expect(system.listenerCount()).toBe(0);
    system.setDark(false);
    expect(shownTheme()).toBe("dark");
  });

  test("removes its listener when it unmounts", () => {
    const system = fakeSystemTheme(false);
    vi.stubGlobal("matchMedia", system.matchMedia);
    const { unmount } = render(<ThemeToggle />);
    expect(system.listenerCount()).toBe(1);

    unmount();
    expect(system.listenerCount()).toBe(0);
  });

  test("still marks the choice when the browser blocks storage", async () => {
    const user = userEvent.setup();
    vi.stubGlobal("matchMedia", fakeSystemTheme(false).matchMedia);
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("SecurityError");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("SecurityError");
    });
    render(<ThemeToggle />);
    expect(pressed()).toEqual(["System"]);

    await user.click(screen.getByRole("button", { name: "Dark" }));
    expect(shownTheme()).toBe("dark");
    expect(pressed()).toEqual(["Dark"]);
  });
});

describe("hydration", () => {
  let container: HTMLElement;
  let root: Root | null;

  beforeEach(() => {
    container = document.createElement("div");
    document.body.appendChild(container);
    root = null;
  });

  afterEach(() => {
    act(() => root?.unmount());
    container.remove();
  });

  /**
   * Renders `element` to HTML as the server would, puts it in the page, then hydrates it in
   * the browser. Returns every console.error call and every error React recovered from: a
   * hydration mismatch shows up in one of the two.
   */
  async function hydrate(element: ReactNode) {
    container.innerHTML = renderToString(element);
    const consoleErrors = vi.spyOn(console, "error").mockImplementation(() => {});
    const recovered: unknown[] = [];
    await act(async () => {
      root = hydrateRoot(container, element, {
        onRecoverableError: (error) => recovered.push(error),
      });
    });
    return { consoleErrors: consoleErrors.mock.calls, recovered };
  }

  test("puts data-theme back after mount if something removed it (a fresh client <html>)", async () => {
    vi.stubGlobal("matchMedia", fakeSystemTheme(false).matchMedia);
    window.localStorage.setItem(THEME_STORAGE_KEY, "dark");
    delete document.documentElement.dataset.theme;

    render(<ThemeToggle />);

    expect(document.documentElement.dataset.theme).toBe("dark");
  });

  test("with a stored dark preference: no hydration warning, then Dark is pressed", async () => {
    vi.stubGlobal("matchMedia", fakeSystemTheme(false).matchMedia);
    window.localStorage.setItem(THEME_STORAGE_KEY, "dark");

    // The server cannot read localStorage, so its HTML presses no button at all (not System
    // on a page whose stored choice is Dark).
    const serverHtml = renderToString(<ThemeToggle />);
    expect(serverHtml).not.toMatch(/aria-pressed="true"/);
    expect(serverHtml.match(/aria-pressed="false"/g)).toHaveLength(3);

    const { consoleErrors, recovered } = await hydrate(<ThemeToggle />);

    expect(consoleErrors).toEqual([]);
    expect(recovered).toEqual([]);
    expect(pressed()).toEqual(["Dark"]);
  });

  test("the check above would catch a mismatch: a toggle reading storage while rendering", async () => {
    // A naive toggle that presses Dark on the client's first render but not on the server.
    let onServer = true;
    function NaiveToggle() {
      return (
        <button type="button" aria-pressed={!onServer}>
          Dark
        </button>
      );
    }
    // Flipped after the server render and before hydration, as reading storage would be.
    const naive = <NaiveToggle />;
    container.innerHTML = renderToString(naive);
    onServer = false;
    const consoleErrors = vi.spyOn(console, "error").mockImplementation(() => {});
    await act(async () => {
      root = hydrateRoot(container, naive, { onRecoverableError: () => {} });
    });

    const logged = consoleErrors.mock.calls.map((call) => String(call[0])).join("\n");
    expect(logged).toMatch(/hydrat/i);
  });
});
