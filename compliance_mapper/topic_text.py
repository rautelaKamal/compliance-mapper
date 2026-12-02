"""Build the text that represents a topic in the search index.

This is the single most leakage-sensitive function in the project. When we test on
standard X, the topic text must contain nothing from X: otherwise the search would be
"finding text it was built from" and the score would be inflated.
"""

from collections import defaultdict
from collections.abc import Iterable

from compliance_mapper.records import Section, Topic

DEFAULT_MAX_CHARS = 2000

# The live service's index (week 3). It holds EVERY standard's linked text, because a live
# query is a company's own rule, not a section of a standard, so there is nothing to hold
# out. No eval ever reads it: eval code only reads variant_name(X) = "exclude:<X>", which
# can never equal this label (it does not start with "exclude:").
LIVE_VARIANT = "live:all-standards"


def variant_name(exclude_standard: str) -> str:
    """Return the database variant label for an index that excludes one standard.

    Embeddings are stored per variant so a search for held-out standard X can only ever
    read vectors that were built without X.
    """
    if not exclude_standard:
        raise ValueError("exclude_standard must be a standard name")
    return f"exclude:{exclude_standard}"


def sections_by_topic(sections: Iterable[Section]) -> dict[str, list[Section]]:
    """Group sections under every CRE they are expert-linked to.

    Only 'Linked To' links count, so machine-made links never shape the topic text.
    """
    grouped: dict[str, list[Section]] = defaultdict(list)
    for section in sections:
        for cre_id in section.expert_cre_ids():
            grouped[cre_id].append(section)
    return dict(grouped)


def build_topic_text(
    topic: Topic,
    linked_sections: Iterable[Section],
    exclude_standard: str,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> str:
    """Return name + description + other standards' linked section texts for one topic.

    Steps, in plain words:
    1. start with the topic name (and description, which OpenCRE does not provide);
    2. add the text of sections linked to this topic, skipping every section from
       exclude_standard (the held-out standard) and every non-expert link;
    3. drop empty and duplicate texts, keep a fixed order (standard, section id);
    4. cut to max_chars so long topics do not depend on the tokenizer's truncation.
    """
    parts = [topic.name.strip()]
    if topic.description:
        parts.append(topic.description.strip())
    kept = [
        s
        for s in linked_sections
        if s.standard_name != exclude_standard and topic.cre_id in s.expert_cre_ids()
    ]
    seen = set(parts)
    for section in sorted(kept, key=lambda s: (s.standard_name, s.section_id)):
        text = section.section_text.strip()
        if text and text not in seen:
            parts.append(text)
            seen.add(text)
    return "\n".join(parts)[:max_chars]


def build_live_topic_text(
    topic: Topic, linked_sections: Iterable[Section], max_chars: int = DEFAULT_MAX_CHARS
) -> str:
    """Topic text for the live index: name + every standard's expert-linked section texts.

    It is build_topic_text with nothing held out (no standard is named ""), so the text
    rule still lives in one function only. Never use it for an eval index.
    """
    return build_topic_text(topic, linked_sections, exclude_standard="", max_chars=max_chars)
