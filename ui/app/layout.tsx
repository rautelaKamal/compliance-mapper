import type { Metadata } from "next";
import { Inter } from "next/font/google";
import type { ReactNode } from "react";
import { SiteFooter } from "../components/shell/SiteFooter";
import { SiteHeader } from "../components/shell/SiteHeader";
import { THEME_SCRIPT } from "../lib/theme";
// The design tokens first: globals.css and every CSS Module read their variables.
import "./tokens.css";
import "./globals.css";

export const metadata: Metadata = {
  title: { default: "compliance-mapper", template: "%s | compliance-mapper" },
  description: "Map a security rule to OpenCRE topics and review the suggestions.",
};

// Inter, through Next.js's built-in font loader: the font files are fetched when the app is
// built and served by this app, so a browser never asks Google for them. It sets the CSS
// variable --font-inter, which --font-sans in tokens.css lists first.
const inter = Inter({ subsets: ["latin"], variable: "--font-inter", display: "swap" });

/**
 * The frame of every page: the theme script, a skip link, the top bar with the product
 * name, navigation and theme switch, the page itself, and a footer that says plainly that
 * there is no login yet.
 */
export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    // The head script sets data-theme on <html> before React hydrates, so the browser's
    // <html> differs from the server's on purpose. suppressHydrationWarning tells React to
    // expect that, for this one element's own attributes only (not its children): the
    // standard Next.js pattern for a theme set before the first paint.
    <html lang="en" className={inter.variable} suppressHydrationWarning>
      <head>
        {/* Runs before the first paint, so the page never flashes the wrong theme
            (lib/theme.ts). Safe to inline: THEME_SCRIPT is a constant string written in
            this repo, built only from two constants, with no user input in it. */}
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body>
        <a href="#main" className="skip-link">
          Skip to content
        </a>
        <SiteHeader />
        <main id="main" className="site-main">
          {children}
        </main>
        <SiteFooter />
      </body>
    </html>
  );
}
