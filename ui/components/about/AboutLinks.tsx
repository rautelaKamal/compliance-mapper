import styles from "./AboutLinks.module.css";

export type AboutLink = { href: string; label: string; detail: string };

type Props = {
  links: AboutLink[];
};

/**
 * The project's documents as a plain list: each link's text names the document on its
 * own (it makes sense out of context), and a short muted line says what is in it. They
 * open in the same tab; rel="noopener noreferrer" because they lead off this site.
 */
export function AboutLinks({ links }: Props) {
  return (
    <ul className={styles.list}>
      {links.map((link) => (
        <li key={link.label} className={styles.item}>
          <a href={link.href} rel="noopener noreferrer" className={styles.link}>
            {link.label}
          </a>
          <span className={styles.detail}>{link.detail}</span>
        </li>
      ))}
    </ul>
  );
}
