import type { Metadata } from "next";
import { Inter } from "next/font/google";
import type { ReactNode } from "react";
import { SiteFooter } from "../components/shell/SiteFooter";
import { SiteHeader } from "../components/shell/SiteHeader";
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
 * The frame of every page: a skip link, the top bar with the product name and navigation,
 * the page itself, and a footer that says plainly that there is no login yet.
 */
export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={inter.variable}>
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
