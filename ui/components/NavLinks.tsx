"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import styles from "./shell/NavLinks.module.css";

// The pages in the top bar: mapping a rule, the review queue, and how the service works.
const LINKS = [
  { href: "/", label: "Map" },
  { href: "/review", label: "Review queue" },
  { href: "/about", label: "About" },
];

/**
 * The main navigation. The current page's link gets aria-current="page", which screen
 * readers announce and the stylesheet underlines; other pages (e.g. a topic) mark none.
 */
export function NavLinks() {
  const pathname = usePathname();
  return (
    <nav aria-label="Main" className={styles.nav}>
      <ul className={styles.list}>
        {LINKS.map((link) => (
          <li key={link.href} className={styles.item}>
            <Link
              href={link.href}
              className={styles.link}
              aria-current={pathname === link.href ? "page" : undefined}
            >
              {link.label}
            </Link>
          </li>
        ))}
      </ul>
    </nav>
  );
}
