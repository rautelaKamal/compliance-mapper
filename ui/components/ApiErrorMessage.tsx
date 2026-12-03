import type { ErrorDetail } from "../lib/api-types";
import { describeApiError } from "../lib/api-errors";

type Props = { status: number; detail: ErrorDetail };

/**
 * Shows an API failure readably: a title from the status (404, 409, 422, ...) and the API's
 * detail, one line per problem. role="alert" makes screen readers announce it at once.
 */
export function ApiErrorMessage({ status, detail }: Props) {
  const text = describeApiError(status, detail);
  return (
    <div role="alert" className="message message-error">
      <p className="message-title">{text.title}</p>
      {text.lines.length === 1 ? (
        <p>{text.lines[0]}</p>
      ) : (
        <ul>
          {text.lines.map((line, index) => (
            <li key={index}>{line}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
