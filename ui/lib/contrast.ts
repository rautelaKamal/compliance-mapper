// WCAG 2.x colour contrast for hex colours, and the colour pairs the UI must keep readable.
// tests/contrast.test.ts reads both themes from app/tokens.css and checks every pair below,
// so a token change that breaks contrast fails the tests. The formulas are the ones in
// WCAG 2.2, "relative luminance" and "contrast ratio" (Understanding SC 1.4.3).

/** One colour pair: `fg` drawn on `bg` (token names without "--"), and the ratio it needs. */
export type ContrastPair = {
  fg: string;
  bg: string;
  min: number;
  what: string;
};

// WCAG AA: 4.5:1 for normal-size text (SC 1.4.3), 3:1 for the parts of controls, focus
// rings and graphics that are needed to understand the page (SC 1.4.11).
export const TEXT_MIN = 4.5;
export const NON_TEXT_MIN = 3;

/**
 * Turns "#rgb" or "#rrggbb" into its red, green and blue values (0 to 255). Anything else,
 * including a colour with an alpha channel, is refused: contrast needs an opaque colour.
 */
export function parseHex(hex: string): [number, number, number] {
  const match = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(hex.trim());
  if (!match) {
    throw new Error(`not an opaque hex colour: ${hex}`);
  }
  let digits = match[1];
  if (digits.length === 3) {
    digits = digits
      .split("")
      .map((digit) => digit + digit)
      .join("");
  }
  return [0, 2, 4].map((start) => parseInt(digits.slice(start, start + 2), 16)) as [
    number,
    number,
    number,
  ];
}

/**
 * One sRGB channel (0 to 255) as linear light (0 to 1), the WCAG formula: small values are
 * scaled straight, the rest follow the sRGB curve.
 */
export function linearChannel(value: number): number {
  const c = value / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

/**
 * The relative luminance of a hex colour: 0 for black, 1 for white. Green counts most and
 * blue least, because that is how bright each looks to the eye.
 */
export function relativeLuminance(hex: string): number {
  const [r, g, b] = parseHex(hex).map(linearChannel);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/**
 * The contrast ratio of two hex colours, from 1 (the same) to 21 (black on white). The
 * order does not matter: the lighter colour always goes on top of the fraction.
 */
export function contrastRatio(a: string, b: string): number {
  const la = relativeLuminance(a);
  const lb = relativeLuminance(b);
  return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
}

/** A text pair: `fg` text on a `bg` background needs 4.5:1. */
function text(fg: string, bg: string, what: string): ContrastPair {
  return { fg, bg, min: TEXT_MIN, what };
}

/** A non-text pair: a control edge, focus ring or bar `fg` next to `bg` needs 3:1. */
function nonText(fg: string, bg: string, what: string): ContrastPair {
  return { fg, bg, min: NON_TEXT_MIN, what };
}

/**
 * Every colour pair the UI draws that must meet WCAG AA, checked in both themes. Each one
 * names where it is used, so a failing test says what on screen became hard to read.
 */
export const CONTRAST_PAIRS: readonly ContrastPair[] = [
  // Body text and the two greys for secondary text
  text("color-text", "color-bg", "body text on the page"),
  text("color-text", "color-surface", "body text on a grey surface"),
  text("color-text", "color-surface-hover", "body text on a hovered row or button"),
  text("color-text", "color-accent-soft", "info message and the open queue row"),
  text("color-text-muted", "color-bg", "secondary text on the page"),
  text("color-text-muted", "color-surface", "secondary text on a grey surface"),
  text("color-text-muted", "color-surface-hover", "secondary text in a hovered queue row"),
  text("color-text-muted", "color-accent-soft", "secondary text in the open queue row"),
  text("color-text-subtle", "color-bg", "hints and counters on the page"),
  text("color-text-subtle", "color-surface", "hints and the footer on a grey surface"),
  text("color-text", "color-raised", "body text on a card, a list or the side panel"),
  text("color-text-muted", "color-raised", "secondary text on a card, a list or the side panel"),
  text("color-text-subtle", "color-raised", "hints on a card or in the side panel"),
  // Links and the primary button
  text("color-link", "color-bg", "a link on the page"),
  text("color-link", "color-surface", "a link on a grey surface (an opened topic)"),
  text("color-link", "color-raised", "a link on a card or in the side panel"),
  text("color-accent-text", "color-accent", "the primary button"),
  text("color-accent-text", "color-accent-hover", "the primary button, hovered"),
  // Status: each text on its own background, plus the two that also sit on the page
  text("color-match-text", "color-match-bg", "the match badge and success message"),
  text("color-match-text", "color-bg", "a saved decision's green heading"),
  text("color-related-text", "color-related-bg", "the related badge"),
  text("color-nomatch-text", "color-nomatch-bg", "the no match badge"),
  text("color-warning-text", "color-warning-bg", "the warning banner and badge"),
  text("color-error-text", "color-error-bg", "the error message"),
  text("color-error-text", "color-bg", "error text on the page"),
  // Parts of controls, the focus ring and the confidence bar
  nonText("color-border-control", "color-bg", "a text field's edge on the page"),
  nonText("color-border-control", "color-surface", "a text field's edge on a grey surface"),
  nonText("color-border-control", "color-raised", "a text field's edge on a card"),
  nonText("color-focus", "color-bg", "the focus ring on the page"),
  nonText("color-focus", "color-surface", "the focus ring on a grey surface"),
  nonText("color-focus", "color-raised", "the focus ring on a card or in the side panel"),
  nonText("color-accent", "color-bg", "the current page's line under the top bar link"),
  nonText("color-accent", "color-accent-soft", "the edge of the chosen review decision"),
  nonText("color-text-muted", "color-border", "the confidence bar's fill on its track"),
  nonText("color-text-muted", "color-bg", "the confidence bar's fill on the page"),
  nonText("color-text-muted", "color-raised", "the confidence bar's fill in the candidate list"),
];
