import type { AutoAccept } from "../../lib/final-results";

type Props = {
  autoAccept: AutoAccept;
};

/** A threshold or precision target as the page shows it: 2 decimals, e.g. 0.7 -> "0.70". */
export function formatThreshold(value: number): string {
  return value.toFixed(2);
}

/**
 * One line on auto-accept, from step 6b's auto-accept report. It says "off" only when that
 * report chose no threshold (chosen_threshold is null); otherwise it shows the threshold
 * chosen on DEV. The precision target comes from the same report.
 */
export function AutoAcceptNote({ autoAccept }: Props) {
  const target = formatThreshold(autoAccept.precisionTarget);
  return (
    <div className="message message-info">
      {autoAccept.chosenThreshold === null ? (
        <p>
          Auto-accept is off: on DEV, no confidence threshold made precision reliably reach{" "}
          {target} (the lower end of its 95% confidence interval stayed below it), so every
          mapping goes to a human reviewer.
        </p>
      ) : (
        <p>
          Auto-accept threshold chosen on DEV: {formatThreshold(autoAccept.chosenThreshold)},
          for the precision target of {target}.
        </p>
      )}
    </div>
  );
}
