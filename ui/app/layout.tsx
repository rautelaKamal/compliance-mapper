import type { Metadata } from "next";
import type { ReactNode } from "react";
import { NavLinks } from "../components/NavLinks";
import "./globals.css";

export const metadata: Metadata = {
  title: { default: "compliance-mapper", template: "%s | compliance-mapper" },
  description: "Map a security rule to OpenCRE topics and review the suggestions.",
};

/**
 * The frame of every page: a skip link, the site name and navigation, the page itself, and
 * a footer that says plainly that there is no login yet.
 */
export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <a href="#main" className="skip-link">
          Skip to content
        </a>
        <header className="site-header">
          <p className="site-name">compliance-mapper</p>
          <NavLinks />
        </header>
        <main id="main">{children}</main>
        <footer className="site-footer">
          <p>
            No login yet: anyone who can open this UI can save review decisions. Run it only
            where you trust everyone who can reach it.
          </p>
        </footer>
      </body>
    </html>
  );
}
