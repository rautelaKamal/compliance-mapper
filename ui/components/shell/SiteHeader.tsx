import { NavLinks } from "../NavLinks";
import styles from "./SiteHeader.module.css";
import { ThemeToggle } from "./ThemeToggle";

/**
 * The top bar of every page: the product name as plain text (with a small neutral mark,
 * hidden from screen readers), the main navigation, and the theme switch at the right end.
 */
export function SiteHeader() {
  return (
    <header className={styles.bar}>
      <div className={styles.inner}>
        <p className={styles.brand}>
          <span className={styles.mark} aria-hidden="true" />
          compliance-mapper
        </p>
        <NavLinks />
        <ThemeToggle />
      </div>
    </header>
  );
}
