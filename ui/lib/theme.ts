// The light/dark theme: the user's preference, the theme it resolves to, and the small
// script that sets that theme before the page is first painted.
//
// Two words matter here:
// - the preference is what the user chose in the top bar: "system", "light" or "dark". It
//   is kept in localStorage, and "system" is the default;
// - the theme is what the page shows, "light" or "dark": <html data-theme="..."> always
//   carries the resolved theme, never "system", and app/tokens.css switches on it.

export type ThemePreference = "system" | "light" | "dark";
export type Theme = "light" | "dark";

/** The localStorage key of the preference; prefixed so it cannot clash with another app. */
export const THEME_STORAGE_KEY = "compliance-mapper:theme";

/** The media query that is true when the operating system is set to dark. */
export const DARK_QUERY = "(prefers-color-scheme: dark)";

/** The part of the browser's Storage this module uses, so tests can pass a plain object. */
export type PreferenceStorage = Pick<Storage, "getItem" | "setItem">;

/** True for the three values a stored preference may have; anything else is ignored. */
export function isThemePreference(value: unknown): value is ThemePreference {
  return value === "system" || value === "light" || value === "dark";
}

/**
 * The browser's localStorage, or null when there is none. Even reading
 * `window.localStorage` throws when the browser blocks site data, hence the try/catch.
 */
export function browserStorage(): PreferenceStorage | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null;
  }
}

/**
 * The stored preference. A missing or unknown value, no storage, or a storage that throws
 * all give "system", the default.
 */
export function readPreference(storage: PreferenceStorage | null): ThemePreference {
  try {
    const stored = storage?.getItem(THEME_STORAGE_KEY);
    return isThemePreference(stored) ? stored : "system";
  } catch {
    return "system";
  }
}

/**
 * Stores the preference. A storage that throws (full, or blocked) is ignored: the theme
 * still changes for this page view, it is only not remembered.
 */
export function writePreference(storage: PreferenceStorage | null, value: ThemePreference): void {
  try {
    storage?.setItem(THEME_STORAGE_KEY, value);
  } catch {
    // Not remembered; nothing else to do.
  }
}

/** The theme a preference shows: "system" follows the operating system, the others win. */
export function resolveTheme(preference: ThemePreference, systemPrefersDark: boolean): Theme {
  if (preference === "system") {
    return systemPrefersDark ? "dark" : "light";
  }
  return preference;
}

/**
 * The operating system's dark-mode media query, or null where the browser has none (old
 * browsers, and jsdom in the tests).
 */
export function darkQuery(): MediaQueryList | null {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return null;
  }
  return window.matchMedia(DARK_QUERY);
}

/** True when the operating system is set to dark; false when that cannot be known. */
export function systemPrefersDark(): boolean {
  return darkQuery()?.matches ?? false;
}

/**
 * Calls `onChange` with the new theme each time the operating system switches between
 * light and dark. Returns the function that stops listening (a no-op where there is no
 * media query).
 */
export function watchSystemTheme(onChange: (theme: Theme) => void): () => void {
  const query = darkQuery();
  if (query === null) {
    return () => {};
  }
  const listener = (event: MediaQueryListEvent) => onChange(event.matches ? "dark" : "light");
  query.addEventListener("change", listener);
  return () => query.removeEventListener("change", listener);
}

/** Shows a theme: sets data-theme on <html>, which switches the token set in tokens.css. */
export function applyTheme(theme: Theme): void {
  document.documentElement.dataset.theme = theme;
}

/**
 * The script app/layout.tsx puts in <head>. The browser runs it before it paints anything,
 * so the page never shows the wrong theme first. It does what readPreference, resolveTheme
 * and applyTheme do, written out in plain browser JavaScript because it runs before any of
 * the app's code has loaded. Both values in it are the constants above, never user input.
 */
export const THEME_SCRIPT = `(function () {
  var preference = "system";
  try {
    var stored = window.localStorage.getItem(${JSON.stringify(THEME_STORAGE_KEY)});
    if (stored === "system" || stored === "light" || stored === "dark") preference = stored;
  } catch (e) {}
  var dark = preference === "dark";
  if (preference === "system") {
    try {
      dark = window.matchMedia(${JSON.stringify(DARK_QUERY)}).matches;
    } catch (e) {}
  }
  document.documentElement.dataset.theme = dark ? "dark" : "light";
})();`;
