"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

// The two pages a reviewer moves between.
const LINKS = [
  { href: "/", label: "Map a control" },
  { href: "/review", label: "Review queue" },
];

/** The main navigation; the current page's link is marked with aria-current="page". */
export function NavLinks() {
  const pathname = usePathname();
  return (
    <nav aria-label="Main">
      <ul className="nav-list">
        {LINKS.map((link) => (
          <li key={link.href}>
            <Link href={link.href} aria-current={pathname === link.href ? "page" : undefined}>
              {link.label}
            </Link>
          </li>
        ))}
      </ul>
    </nav>
  );
}
