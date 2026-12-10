"use client";

import { useId, useState, type KeyboardEvent } from "react";
import { getTopic, type ApiFailure } from "../lib/api-client";
import { ApiErrorMessage } from "./ApiErrorMessage";
import styles from "./TopicPicker.module.css";

// A topic id the reviewer added for "correct", with the name the API returned for it.
export type CheckedTopic = { cre_id: string; name: string };

type Props = { topics: CheckedTopic[]; onChange: (topics: CheckedTopic[]) => void };

/**
 * Lets the reviewer name the right topics for a "correct" decision, one id at a time. Each
 * id is checked with GET /topics/{id} before it is added, and its name is shown, so the
 * reviewer sees what they are about to save. Unknown ids are not added.
 */
export function TopicPicker({ topics, onChange }: Props) {
  const [idText, setIdText] = useState("");
  const [checking, setChecking] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const inputId = useId();
  const hintId = useId();

  /** Check the typed id with the API and add it to the list if the topic exists. */
  async function addTopic() {
    const creId = idText.trim();
    setFailure(null);
    if (creId === "") {
      setProblem("Enter a topic id first.");
      return;
    }
    if (topics.some((topic) => topic.cre_id === creId)) {
      setProblem(`Topic ${creId} is already in the list.`);
      return;
    }
    setProblem(null);
    setChecking(true);
    const answer = await getTopic(creId);
    setChecking(false);
    if (!answer.ok) {
      setFailure(answer);
      return;
    }
    onChange([...topics, { cre_id: answer.data.cre_id, name: answer.data.name }]);
    setIdText("");
  }

  /** Enter in the id field adds the id; without this it would submit the whole review form. */
  function handleKeyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (event.key === "Enter") {
      event.preventDefault();
      void addTopic();
    }
  }

  return (
    <fieldset className={styles.picker}>
      <legend className={styles.legend}>Correct topics</legend>
      <p id={hintId} className={styles.hint}>
        Enter one topic id at a time (for example 123-456) and press &ldquo;Check and
        add&rdquo;. Each id is looked up first and its name shown below.
      </p>
      <div className={styles.field}>
        <label className="label" htmlFor={inputId}>
          Topic id
        </label>
        <div className={styles.row}>
          <input
            id={inputId}
            className={`input ${styles.input}`}
            type="text"
            value={idText}
            aria-describedby={hintId}
            onChange={(event) => setIdText(event.target.value)}
            onKeyDown={handleKeyDown}
          />
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => void addTopic()}
            disabled={checking}
          >
            {checking ? "Checking…" : "Check and add"}
          </button>
        </div>
      </div>
      {problem !== null && (
        <p role="alert" className="message message-error">
          {problem}
        </p>
      )}
      {failure !== null && <ApiErrorMessage status={failure.status} detail={failure.detail} />}
      {topics.length > 0 && (
        <ul aria-label="Checked topics" className={styles.list}>
          {topics.map((topic) => (
            <li key={topic.cre_id} className={styles.item}>
              <span className={styles.topic}>
                <span className={styles.name}>{topic.name}</span>{" "}
                <code className={styles.id}>{topic.cre_id}</code>
              </span>{" "}
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                aria-label={`Remove topic ${topic.cre_id}`}
                onClick={() => onChange(topics.filter((other) => other.cre_id !== topic.cre_id))}
              >
                Remove
              </button>
            </li>
          ))}
        </ul>
      )}
    </fieldset>
  );
}
