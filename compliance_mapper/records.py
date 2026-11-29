"""Plain data records for the ingestion JSONL files (see docs/CONTRACTS.md section 1).

Everything downstream (loader, eval, leakage) reads data through these few functions,
so the file format lives in exactly one place.
"""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# The only link type that counts as an expert mapping (our answer key).
EXPERT_LINK = "Linked To"


@dataclass(frozen=True)
class Link:
    """One link from a standard section to a CRE topic, with OpenCRE's link type verbatim."""

    cre_id: str
    link_type: str


@dataclass(frozen=True)
class Topic:
    """One OpenCRE topic (a 'CRE'). description is None because OpenCRE has none."""

    cre_id: str
    name: str
    description: str | None = None
    parent_cre_ids: list[str] = field(default_factory=list)
    related_cre_ids: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Section:
    """One section of a standard (e.g. ASVS V1.1.1) and the topics it links to."""

    standard_name: str
    section_id: str
    section_text: str
    hyperlink: str | None
    opencre_doc_id: str
    links: list[Link] = field(default_factory=list)

    def expert_cre_ids(self) -> list[str]:
        """Return the sorted unique CRE ids linked by experts ('Linked To' only).

        Machine-made 'Automatically linked to' links are excluded on purpose: they are
        not an answer key, they are someone else's model output.
        """
        return sorted({link.cre_id for link in self.links if link.link_type == EXPERT_LINK})


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts, skipping blank lines."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write dicts as JSONL with sorted keys, so the same data always gives the same bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def topic_from_dict(row: dict[str, Any]) -> Topic:
    """Build a Topic from one topics.jsonl row."""
    return Topic(
        cre_id=row["cre_id"],
        name=row["name"],
        description=row.get("description"),
        parent_cre_ids=list(row.get("parent_cre_ids", [])),
        related_cre_ids=list(row.get("related_cre_ids", [])),
        tags=list(row.get("tags", [])),
    )


def section_from_dict(row: dict[str, Any]) -> Section:
    """Build a Section from one sections.jsonl row."""
    return Section(
        standard_name=row["standard_name"],
        section_id=row["section_id"],
        section_text=row.get("section_text") or "",
        hyperlink=row.get("hyperlink"),
        opencre_doc_id=row.get("opencre_doc_id", ""),
        links=[Link(cre_id=x["cre_id"], link_type=x["link_type"]) for x in row.get("links", [])],
    )


def read_topics(path: Path) -> list[Topic]:
    """Read topics.jsonl into Topic records."""
    return [topic_from_dict(row) for row in read_jsonl(path)]


def read_sections(path: Path) -> list[Section]:
    """Read sections.jsonl into Section records."""
    return [section_from_dict(row) for row in read_jsonl(path)]


def topic_to_dict(topic: Topic) -> dict[str, Any]:
    """Turn a Topic back into a topics.jsonl row."""
    return asdict(topic)


def section_to_dict(section: Section) -> dict[str, Any]:
    """Turn a Section back into a sections.jsonl row."""
    return asdict(section)
