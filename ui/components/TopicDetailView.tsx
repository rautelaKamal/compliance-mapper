"use client";

import Link from "next/link";
import { Fragment, useEffect, useState } from "react";
import { getTopic, type ApiResult } from "../lib/api-client";
import type { LinkedSection, TopicDetail } from "../lib/api-types";
import { isWebLink } from "../lib/format";
import { ApiErrorMessage } from "./ApiErrorMessage";

type Props = { creId: string; headingLevel: 2 | 3 };

/**
 * Loads one topic (GET /topics/{cre_id}) and shows its name and the sections of standards
 * that experts linked to it. It loads once per mount; give it a new `key` to load another id.
 */
export function TopicDetailView({ creId, headingLevel }: Props) {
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
    return <p role="status">Loading topic {creId}…</p>;
  }
  if (!result.ok) {
    return <ApiErrorMessage status={result.status} detail={result.detail} />;
  }
  return <TopicBody topic={result.data} headingLevel={headingLevel} />;
}

/** The topic's name, its parent topics and the table of linked sections. */
function TopicBody({ topic, headingLevel }: { topic: TopicDetail; headingLevel: 2 | 3 }) {
  const Heading = headingLevel === 2 ? "h2" : "h3";
  return (
    <div className="topic">
      <Heading>
        {topic.name} <code>{topic.cre_id}</code>
      </Heading>
      <p>
        Parent topics:{" "}
        {topic.parent_cre_ids.length === 0
          ? "none"
          : topic.parent_cre_ids.map((parentId, index) => (
              <Fragment key={parentId}>
                {index > 0 && ", "}
                <Link href={`/topics/${encodeURIComponent(parentId)}`}>{parentId}</Link>
              </Fragment>
            ))}
      </p>
      <LinkedSectionsTable sections={topic.linked_sections} />
    </div>
  );
}

/** The sections experts linked to the topic: standard, section id, text and link. */
function LinkedSectionsTable({ sections }: { sections: LinkedSection[] }) {
  if (sections.length === 0) {
    return <p>No sections of standards are linked to this topic.</p>;
  }
  return (
    <div className="table-scroll">
      <table>
        <caption>Sections of standards linked to this topic by experts ({sections.length})</caption>
        <thead>
          <tr>
            <th scope="col">Standard</th>
            <th scope="col">Section</th>
            <th scope="col">Text</th>
            <th scope="col">Link</th>
          </tr>
        </thead>
        <tbody>
          {sections.map((section, index) => (
            <tr key={`${section.standard_name}|${section.section_id}|${index}`}>
              <td>{section.standard_name}</td>
              <td>{section.section_id}</td>
              <td>{section.section_text}</td>
              <td>
                <SectionLink section={section} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** A link to the section's page (new tab), or plain text when there is no web address. */
function SectionLink({ section }: { section: LinkedSection }) {
  if (section.hyperlink === null) {
    return <span>none</span>;
  }
  if (!isWebLink(section.hyperlink)) {
    return <span>{section.hyperlink}</span>;
  }
  return (
    <a
      href={section.hyperlink}
      target="_blank"
      rel="noopener noreferrer"
      aria-label={`Open ${section.standard_name} ${section.section_id} (opens in a new tab)`}
    >
      Open
    </a>
  );
}
