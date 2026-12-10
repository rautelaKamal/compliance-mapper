import styles from "./SiteFooter.module.css";

/**
 * The footer of every page. It says plainly that the UI has no login yet, because anyone
 * who can open it can save review decisions with the API token (ui/README.md).
 */
export function SiteFooter() {
  return (
    <footer className={styles.footer}>
      <div className={styles.inner}>
        <p className={styles.note}>
          No login yet: anyone who can open this UI can save review decisions. Run it only
          where you trust everyone who can reach it.
        </p>
      </div>
    </footer>
  );
}
