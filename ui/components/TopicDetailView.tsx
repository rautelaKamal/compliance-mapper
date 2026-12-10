"use client";

import Link from "next/link";
import { Fragment, useEffect, useId, useState } from "react";
import { getTopic, type ApiResult } from "../lib/api-client";
import type { LinkedSection, TopicDetail } from "../lib/api-types";
import { isWebLink } from "../lib/format";
import { ApiErrorMessage } from "./ApiErrorMessage";
import styles from "./TopicDetailView.module.css";

type Props = {
  creId: string;
  headingLevel: 2 | 3;
  // Whether the topic's name and id are shown as a heading first (default true). An opened
  // candidate row passes false: the row right above already shows both.
  showTitle?: boolean;
};

/**
 * Loads one topic (GET /topics/{cre_id}) and shows its name and the sections of standards
 * that experts linked to it. It loads once per mount; give it a new `key` to load another id.
 */
export function TopicDetailView({ creId, headingLevel, showTitle = true }: Props) {
  // null while loading.
  const [result, setResult] = useState<ApiResult<TopicDetail> | null>(null);

  useEffect(() => {
    // Ignore an answer that arrives after the component is gone or the id changed.
    let current = true;
    getTopic(creId).then((answer) => {
      if (current) {
        setResult(answer);
      }
    });
    return () => {
      current = false;
    };
  }, [creId]);

  if (result === null) {
    return (
      <p role="status" className={styles.note}>
        Loading topic {creId}…
      </p>
    );
  }
  if (!result.ok) {
    return <ApiErrorMessage status={result.status} detail={result.detail} />;
  }
  return <TopicBody topic={result.data} headingLevel={headingLevel} showTitle={showTitle} />;
}

type BodyProps = { topic: TopicDetail; headingLevel: 2 | 3; showTitle: boolean };

// The heading level one below each level the topic's title can have.
const LEVEL_BELOW = { 2: 3, 3: 4 } as const;

/**
 * The topic's name with its id (unless showTitle is false), its parent topics and the list
 * of linked sections. The list's heading sits one level below the title; without a title it
 * takes the title's level instead, so the page's heading levels never skip one.
 */
function TopicBody({ topic, headingLevel, showTitle }: BodyProps) {
  const Heading = headingLevel === 2 ? "h2" : "h3";
  const listLevel = showTitle ? LEVEL_BELOW[headingLevel] : headingLevel;
  return (
    <div className={styles.topic}>
      {showTitle && (
        <Heading className={styles.title}>
          {topic.name} <code className={styles.creId}>{topic.cre_id}</code>
        </Heading>
      )}
      <p className={styles.parents}>
        Parent topics:{" "}
        {topic.parent_cre_ids.length === 0
          ? "none"
          : topic.parent_cre_ids.map((parentId, index) => (
              <Fragment key={parentId}>
                {index > 0 && ", "}
                <Link href={`/topics/${encodeURIComponent(parentId)}`} className={styles.idLink}>
                  {parentId}
                </Link>
              </Fragment>
            ))}
      </p>
      <LinkedSectionList
        sections={topic.linked_sections}
        headingLevel={listLevel}
        topicName={showTitle ? null : topic.name}
      />
    </div>
  );
}

// The heading element for each level the list's heading can have.
const LIST_HEADING = { 2: "h2", 3: "h3", 4: "h4" } as const;

type ListProps = {
  sections: LinkedSection[];
  headingLevel: keyof typeof LIST_HEADING;
  // The topic's name, when no title above already gives it (an opened candidate row): it is
  // added to the heading for screen readers only, so several opened rows do not all have
  // the same heading. null when the title shows the name.
  topicName: string | null;
};

/**
 * The sections experts linked to the topic, one list item each: standard, section id and
 * link on the first line, the section's text below. A stacked list rather than a table,
 * because the view also sits in narrow places (the review side panel), where four table
 * columns would squeeze the text. The list is named by its heading, at the level TopicBody
 * gives it.
 */
function LinkedSectionList({ sections, headingLevel, topicName }: ListProps) {
  const headingId = useId();
  const SubHeading = LIST_HEADING[headingLevel];
  if (sections.length === 0) {
    return <p className={styles.note}>No sections of standards are linked to this topic.</p>;
  }
  return (
    <div className={styles.linked}>
      <SubHeading id={headingId} className={styles.listTitle}>
        Sections of standards linked to this topic by experts ({sections.length})
        {topicName !== null && <span className="visually-hidden">: {topicName}</span>}
      </SubHeading>
      <ul aria-labelledby={headingId} className={styles.sections}>
        {sections.map((section, index) => (
          <li key={`${section.standard_name}|${section.section_id}|${index}`} className={styles.section}>
            <div className={styles.sectionHead}>
              <span className={styles.standard}>{section.standard_name}</span>
              <code className={styles.sectionId}>{section.section_id}</code>
              <SectionLink section={section} />
            </div>
            <p className={styles.sectionText}>{section.section_text}</p>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** A link to the section's page (new tab), or plain text when there is no web address. */
function SectionLink({ section }: { section: LinkedSection }) {
  if (section.hyperlink === null) {
    return <span className={styles.noLink}>No link</span>;
  }
  if (!isWebLink(section.hyperlink)) {
    return <span className={styles.noLink}>{section.hyperlink}</span>;
  }
  return (
    <a
      href={section.hyperlink}
      target="_blank"
      rel="noopener noreferrer"
      aria-label={`Open ${section.standard_name} ${section.section_id} (opens in a new tab)`}
      className={styles.open}
    >
      Open <span aria-hidden="true">↗</span>
    </a>
  );
}
