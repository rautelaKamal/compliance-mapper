import { useId } from "react";
import styles from "./ExampleRules.module.css";

// Example rules to try, checked by the lead. None comes from policy_rules/rules.jsonl: those
// rules are still unlabelled, so they must not be suggested here.
export const EXAMPLE_RULES = [
  "All admin logins need an OTP",
  "Passwords must be hashed with a slow, salted algorithm",
  "All admin actions must be logged",
  "Data sent over the network must be encrypted with TLS",
] as const;

type Props = { onPick: (rule: string) => void };

/**
 * A row of example rules as small buttons. Clicking one hands its text to `onPick`, which
 * fills the rule field; it never sends the rule, so the user can still read or edit it.
 */
export function ExampleRules({ onPick }: Props) {
  const labelId = useId();
  return (
    <div className={styles.examples}>
      <p id={labelId} className={styles.label}>
        Try an example
      </p>
      <ul aria-labelledby={labelId} className={styles.chips}>
        {EXAMPLE_RULES.map((rule) => (
          <li key={rule}>
            <button type="button" className="btn btn-secondary btn-sm" onClick={() => onPick(rule)}>
              {rule}
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
