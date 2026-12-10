"use client";

import { useEffect, useState, useSyncExternalStore, type ReactNode } from "react";
import {
  applyTheme,
  browserStorage,
  readPreference,
  resolveTheme,
  systemPrefersDark,
  watchSystemTheme,
  writePreference,
  type ThemePreference,
} from "../../lib/theme";
import styles from "./ThemeToggle.module.css";

/** A monitor: "follow the system setting". Decoration only, so hidden from screen readers. */
function MonitorIcon() {
  return (
    <svg className={styles.icon} viewBox="0 0 16 16" aria-hidden="true" focusable="false">
      <rect x="1.75" y="2.75" width="12.5" height="8.5" rx="1.5" />
      <path d="M5.5 14.25h5M8 11.25v3" />
    </svg>
  );
}

/** A sun: a circle with eight short rays. Decoration only. */
function SunIcon() {
  return (
    <svg className={styles.icon} viewBox="0 0 16 16" aria-hidden="true" focusable="false">
      <circle cx="8" cy="8" r="2.75" />
      <path d="M8 1.75v1.5M8 12.75v1.5M1.75 8h1.5M12.75 8h1.5M3.58 3.58l1.06 1.06M11.36 11.36l1.06 1.06M3.58 12.42l1.06-1.06M11.36 4.64l1.06-1.06" />
    </svg>
  );
}

/** A crescent moon: a long outer arc closed by a shorter inner one. Decoration only. */
function MoonIcon() {
  return (
    <svg className={styles.icon} viewBox="0 0 16 16" aria-hidden="true" focusable="false">
      <path d="M10.75 3.25A5.5 5.5 0 1 0 13.3 9.4 4.5 4.5 0 0 1 10.75 3.25Z" />
    </svg>
  );
}

// The three choices, in the order they are shown. The label is each button's name.
const OPTIONS: { value: ThemePreference; label: string; icon: ReactNode }[] = [
  { value: "system", label: "System", icon: <MonitorIcon /> },
  { value: "light", label: "Light", icon: <SunIcon /> },
  { value: "dark", label: "Dark", icon: <MoonIcon /> },
];

/** useSyncExternalStore's subscribe: nothing to listen to (a click re-renders by state). */
function subscribeToNothing(): () => void {
  return () => {};
}

/** The preference in localStorage, read in the browser. */
function storedPreference(): ThemePreference {
  return readPreference(browserStorage());
}

/**
 * On the server, and while React hydrates, the preference is not known (null): see below.
 * No button is shown as pressed then, rather than System pressed on a page whose stored
 * choice is Light or Dark.
 */
function serverPreference(): ThemePreference | null {
  return null;
}

/**
 * The theme switch in the top bar: three small buttons, System, Light and Dark, each with
 * an icon and aria-pressed on the current one. A click stores the choice, shows its theme
 * at once, and keeps following the operating system while System is chosen.
 *
 * No hydration mismatch: the server cannot read localStorage, so it renders no button as
 * pressed. useSyncExternalStore renders the first browser pass with the same server value
 * (null), so the markup matches, then re-renders at once with the stored value. The page's
 * colours never wait for this: the head script set data-theme before the first paint
 * (lib/theme.ts, THEME_SCRIPT).
 */
export function ThemeToggle() {
  const stored = useSyncExternalStore<ThemePreference | null>(
    subscribeToNothing,
    storedPreference,
    serverPreference,
  );
  // The button clicked in this page view. It wins over the stored value, so the toggle
  // stays right even when the browser blocks storage and the choice cannot be saved.
  const [chosen, setChosen] = useState<ThemePreference | null>(null);
  const preference = chosen ?? stored;

  // Apply the theme again after the toggle mounts, from the real stored preference (not
  // the server's null). Normally this sets what the head script already set, so nothing
  // changes; but if React ever mounts <html> afresh on the client (when it gives up on
  // hydrating the page), the head script's data-theme is gone, and this puts it back.
  useEffect(() => {
    applyTheme(resolveTheme(chosen ?? storedPreference(), systemPrefersDark()));
  }, [chosen]);

  // While System is chosen, follow the operating system's switch between light and dark.
  // The cleanup stops listening when another choice is made or the toggle unmounts.
  useEffect(() => {
    if (preference !== "system") {
      return;
    }
    return watchSystemTheme(applyTheme);
  }, [preference]);

  /** Stores the choice, shows its theme now, and marks its button as pressed. */
  function choose(next: ThemePreference) {
    writePreference(browserStorage(), next);
    applyTheme(resolveTheme(next, systemPrefersDark()));
    setChosen(next);
  }

  return (
    <div role="group" aria-label="Theme" className={styles.group}>
      {OPTIONS.map((option) => (
        <button
          key={option.value}
          type="button"
          className={styles.option}
          aria-pressed={preference === option.value}
          title={option.label}
          onClick={() => choose(option.value)}
        >
          {option.icon}
          <span className="visually-hidden">{option.label}</span>
        </button>
      ))}
    </div>
  );
}
