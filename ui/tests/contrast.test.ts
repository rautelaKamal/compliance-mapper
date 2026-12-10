// Colour contrast of both themes: the WCAG formulas in lib/contrast.ts, then every pair in
// CONTRAST_PAIRS checked against the real values in app/tokens.css, light and dark.
import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, test } from "vitest";
import {
  CONTRAST_PAIRS,
  contrastRatio,
  linearChannel,
  parseHex,
  relativeLuminance,
} from "../lib/contrast";

// Vitest runs from ui/ (as lib/final-results.ts also assumes), so the path starts there.
const TOKENS_CSS = readFileSync(path.join(process.cwd(), "app", "tokens.css"), "utf8");

/**
 * The text of one rule block in tokens.css, from its selector to the first "}" after it.
 * Enough here: the token blocks hold declarations only, never a nested block.
 */
function block(css: string, selector: string): string {
  const start = css.indexOf(`${selector} {`);
  if (start === -1) {
    throw new Error(`no "${selector} {" block in app/tokens.css`);
  }
  const end = css.indexOf("}", start);
  return css.slice(start, end);
}

/**
 * The hex colour tokens of one block, as name (without "--") to value. One declaration per
 * line; lines whose value is not a hex colour (sizes, fonts, shadows) are skipped.
 */
function hexTokens(blockText: string): Map<string, string> {
  const tokens = new Map<string, string>();
  for (const line of blockText.split("\n")) {
    const match = /^\s*--([a-z0-9-]+):\s*(#[0-9a-f]{3,8})\s*;/i.exec(line);
    if (match) {
      tokens.set(match[1], match[2]);
    }
  }
  return tokens;
}

const THEMES = {
  light: hexTokens(block(TOKENS_CSS, ":root")),
  dark: hexTokens(block(TOKENS_CSS, ':root[data-theme="dark"]')),
};

/** A token's value in one theme; a missing token fails the test with its name. */
function token(theme: keyof typeof THEMES, name: string): string {
  const value = THEMES[theme].get(name);
  if (value === undefined) {
    throw new Error(`--${name} is missing or not a hex colour in the ${theme} theme`);
  }
  return value;
}

describe("WCAG contrast formulas", () => {
  test("parseHex reads 6- and 3-digit colours and refuses anything else", () => {
    expect(parseHex("#5e6ad2")).toEqual([94, 106, 210]);
    expect(parseHex("#FFF")).toEqual([255, 255, 255]);
    expect(() => parseHex("#18181b1f")).toThrow("not an opaque hex colour");
    expect(() => parseHex("white")).toThrow("not an opaque hex colour");
  });

  test("linearChannel follows the sRGB curve on both sides of its bend", () => {
    expect(linearChannel(0)).toBe(0);
    expect(linearChannel(255)).toBe(1);
    expect(linearChannel(10)).toBeCloseTo(10 / 255 / 12.92, 10);
    expect(linearChannel(128)).toBeCloseTo(0.2158605, 6);
  });

  test("black and white give the extremes, and order does not matter", () => {
    expect(relativeLuminance("#000000")).toBe(0);
    expect(relativeLuminance("#ffffff")).toBe(1);
    expect(contrastRatio("#000000", "#ffffff")).toBe(21);
    expect(contrastRatio("#ffffff", "#000000")).toBe(21);
    expect(contrastRatio("#777777", "#777777")).toBe(1);
  });

  test("matches a known WCAG value: #767676 on white is 4.54:1", () => {
    expect(contrastRatio("#767676", "#ffffff")).toBeCloseTo(4.54, 2);
  });
});

describe("app/tokens.css", () => {
  test("both themes define the same colour tokens", () => {
    const names = (theme: keyof typeof THEMES) =>
      [...THEMES[theme].keys()].filter((name) => name.startsWith("color-")).sort();
    expect(names("light").length).toBeGreaterThan(0);
    expect(names("dark")).toEqual(names("light"));
  });

  test("every colour variable in the light set is plain hex, so this test can read it", () => {
    const lines = block(TOKENS_CSS, ":root")
      .split("\n")
      .filter((line) => /^\s*--color-/.test(line));
    const notHex = lines.filter((line) => !/:\s*#[0-9a-f]{3,8}\s*;/i.test(line));
    expect(notHex).toEqual([]);
  });
});

describe.each(["light", "dark"] as const)("contrast in the %s theme", (theme) => {
  test.each(CONTRAST_PAIRS.map((pair) => [`${pair.fg} on ${pair.bg}`, pair] as const))(
    "%s",
    (_name, pair) => {
      const ratio = contrastRatio(token(theme, pair.fg), token(theme, pair.bg));
      expect(
        ratio,
        `${theme}: --${pair.fg} on --${pair.bg} (${pair.what}) is ${ratio.toFixed(2)}:1, needs ${pair.min}:1`,
      ).toBeGreaterThanOrEqual(pair.min);
    },
  );
});
