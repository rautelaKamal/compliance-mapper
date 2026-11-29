"""Pure functions that turn raw OpenCRE API JSON into the JSONL contract rows.

No I/O here: every function takes plain dicts/lists and returns new ones, so each rule
in docs/CONTRACTS.md section 1 can be tested on a tiny hand-made example. The second half
of the file holds the completeness checks (extra fields, link cross-check, CSV hierarchy)
that the normalize script reports.
"""

import csv
import io
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

CRE_DOCTYPE = "CRE"
STANDARD_DOCTYPE = "Standard"
CONTAINS = "Contains"
IS_PART_OF = "Is Part Of"
RELATED = "Related"

# Fields the contract knows about. Anything else seen in raw data is reported, not used.
KNOWN_CRE_FIELDS = frozenset({"doctype", "id", "name", "tags", "links"})
KNOWN_SECTION_FIELDS = frozenset(
    {"doctype", "id", "name", "sectionID", "section", "hyperlink", "tags", "links"}
)

# A link as a hashable triple: (opencre_doc_id of the section, cre_id, link_type).
LinkKey = tuple[str, str, str]


# ---------------------------------------------------------------- flattening raw pages


def is_cre_link(link: dict[str, Any]) -> bool:
    """True if a link points at a CRE topic (not at another standard or a tool)."""
    return bool(link.get("document", {}).get("doctype") == CRE_DOCTYPE)


def docs_in_standard_pages(pages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten /standard/<name> pages into one list of section documents, in page order."""
    return [doc for page in pages for doc in page.get("standards", [])]


def cres_in_pages(pages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten /all_cres pages into one list of CRE documents, in page order."""
    return [cre for page in pages for cre in page.get("data", [])]


def cre_ids_in_pages(pages: Iterable[dict[str, Any]]) -> set[str]:
    """Return the ids of all CREs listed on /all_cres pages."""
    return {cre["id"] for cre in cres_in_pages(pages)}


def section_link_cre_ids(pages: Iterable[dict[str, Any]]) -> set[str]:
    """Return every CRE id that any section on these standard pages links to."""
    return {
        link["document"]["id"]
        for doc in docs_in_standard_pages(pages)
        for link in doc.get("links", [])
        if is_cre_link(link)
    }


def missing_cre_ids(referenced: set[str], known: set[str]) -> list[str]:
    """Return, sorted, the referenced CRE ids that are not among the known topics."""
    return sorted(referenced - known)


def unique_cres(cres: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Keep the first copy of each CRE id; return the CREs and how many repeats were dropped.

    Paged APIs can repeat an item across pages; counting repeats makes that visible.
    """
    seen: dict[str, dict[str, Any]] = {}
    repeats = 0
    for cre in cres:
        if cre["id"] in seen:
            repeats += 1
        else:
            seen[cre["id"]] = cre
    return list(seen.values()), repeats


# ---------------------------------------------------------------- topics


def cre_links_of_type(cre: dict[str, Any], ltype: str) -> set[str]:
    """Return the ids of CREs this CRE links to with the given link type."""
    return {
        link["document"]["id"]
        for link in cre.get("links", [])
        if is_cre_link(link) and link.get("ltype") == ltype
    }


def parent_index(cres: Iterable[dict[str, Any]]) -> dict[str, set[str]]:
    """Map each CRE id to its parent ids, using both directions the API offers.

    A parent is either a CRE this one 'Is Part Of', or a CRE that lists this one under
    'Contains'. Taking the union means a link recorded on only one side is not lost.
    """
    parents: dict[str, set[str]] = defaultdict(set)
    for cre in cres:
        parents[cre["id"]] |= cre_links_of_type(cre, IS_PART_OF)
        for child_id in cre_links_of_type(cre, CONTAINS):
            parents[child_id].add(cre["id"])
    return dict(parents)


def normalize_topic(cre: dict[str, Any], parents: dict[str, set[str]]) -> dict[str, Any]:
    """Turn one raw CRE document into a topics.jsonl row (docs/CONTRACTS.md section 1).

    description is always None: OpenCRE CREs have no description field.
    """
    return {
        "cre_id": cre["id"],
        "name": cre["name"],
        "description": None,
        "parent_cre_ids": sorted(parents.get(cre["id"], set())),
        "related_cre_ids": sorted(cre_links_of_type(cre, RELATED)),
        "tags": list(cre.get("tags") or []),
    }


def normalize_topics(cres: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Turn raw CRE documents (already de-duplicated) into topic rows sorted by cre_id."""
    cre_list = list(cres)
    parents = parent_index(cre_list)
    rows = [normalize_topic(cre, parents) for cre in cre_list]
    return sorted(rows, key=lambda row: row["cre_id"])


# ---------------------------------------------------------------- sections


def section_id_for(doc: dict[str, Any]) -> str:
    """Return the contract section_id: sectionID if non-empty, else section, else ''."""
    section_id = doc.get("sectionID")
    if section_id:
        return str(section_id)
    return str(doc.get("section") or "")


def section_links(doc: dict[str, Any]) -> list[dict[str, str]]:
    """Return a section's CRE links as sorted unique {cre_id, link_type} dicts.

    Links to other standards or tools are dropped: the contract keeps CRE links only,
    with OpenCRE's ltype verbatim.
    """
    pairs = {
        (link["document"]["id"], link["ltype"])
        for link in doc.get("links", [])
        if is_cre_link(link)
    }
    return [{"cre_id": cre_id, "link_type": ltype} for cre_id, ltype in sorted(pairs)]


def normalize_section(doc: dict[str, Any]) -> dict[str, Any]:
    """Turn one raw standard document into a sections.jsonl row (before duplicate merging)."""
    return {
        "standard_name": doc["name"],
        "section_id": section_id_for(doc),
        "section_text": doc.get("section") or "",
        "hyperlink": doc.get("hyperlink"),
        "opencre_doc_id": doc["id"],
        "links": section_links(doc),
    }


def merge_links(rows: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    """Return the sorted union of the links of several rows."""
    pairs = {(link["cre_id"], link["link_type"]) for row in rows for link in row["links"]}
    return [{"cre_id": cre_id, "link_type": ltype} for cre_id, ltype in sorted(pairs)]


def merge_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge rows that share standard, section_id and text into one row.

    The row with the smallest opencre_doc_id supplies hyperlink and doc id, so the choice
    does not depend on page order; the links are the union of all copies.
    """
    first = min(rows, key=lambda row: row["opencre_doc_id"])
    return {**first, "links": merge_links(rows)}


def merge_exact_duplicates(
    rows: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Merge rows with the same (standard_name, section_id, section_text) into one.

    This is the contract's 'exact duplicate' rule. Returns the rows and, per standard,
    how many extra copies were folded away.
    """
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["standard_name"], row["section_id"], row["section_text"])].append(row)
    merged = [merge_group(group) for group in groups.values()]
    folded: Counter[str] = Counter()
    for (standard, _, _), group in groups.items():
        if len(group) > 1:
            folded[standard] += len(group) - 1
    return merged, dict(sorted(folded.items()))


def group_by_key(rows: Iterable[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Group section rows by (standard_name, section_id), keeping input order inside groups."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["standard_name"], row["section_id"])].append(row)
    return dict(groups)


def disambiguated_id(row: dict[str, Any]) -> str:
    """Return '<section_id> <section_text>' for a row whose section_id is shared.

    Workaround, not part of the contract: some standards (e.g. ETSI) reuse one clause
    number for several different items. Appending the text keeps every item, gives each a
    unique key, and still starts with the official id so it stays recognisable.
    """
    return f"{row['section_id']} {row['section_text']}".strip()


def merge_duplicate_sections(
    rows: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Make (standard_name, section_id) unique and return (rows, stats).

    1. Exact duplicates (same standard, section_id and text) become one row with the
       union of their links, as the contract says.
    2. Rows that still share a key have different texts: a collision. Each row in such a
       group gets disambiguated_id() as its section_id, so nothing is silently lost.
    3. If a renamed id would clash with another row, those rows are dropped and counted
       (we never overwrite one section with another).
    Output is sorted by (standard_name, section_id); stats lists every collision.
    """
    merged, merged_by_standard = merge_exact_duplicates(rows)
    resolved: list[dict[str, Any]] = []
    collisions: list[dict[str, Any]] = []
    for (standard, section_id), group in group_by_key(merged).items():
        if len(group) == 1:
            resolved.extend(group)
            continue
        renamed = [{**row, "section_id": disambiguated_id(row)} for row in group]
        resolved.extend(renamed)
        collisions.append(
            {
                "standard_name": standard,
                "section_id": section_id,
                "rows": len(group),
                "new_section_ids": sorted(row["section_id"] for row in renamed),
            }
        )
    unique = [g[0] for g in group_by_key(resolved).values() if len(g) == 1]
    unique.sort(key=lambda row: (row["standard_name"], row["section_id"]))
    collisions.sort(key=lambda c: (c["standard_name"], c["section_id"]))
    stats = {
        "duplicate_rows_merged": sum(merged_by_standard.values()),
        "duplicate_rows_merged_by_standard": merged_by_standard,
        "collision_keys": len(collisions),
        "collision_rows_renamed": sum(c["rows"] for c in collisions),
        "unresolved_rows_dropped": len(resolved) - len(unique),
        "collisions": collisions,
    }
    return unique, stats


def unique_docs(docs: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Keep the first copy of each raw doc id; return the docs and the repeat count.

    A doc repeated across pages is the same record twice, not a duplicate section.
    """
    seen: dict[str, dict[str, Any]] = {}
    repeats = 0
    for doc in docs:
        if doc["id"] in seen:
            repeats += 1
        else:
            seen[doc["id"]] = doc
    return list(seen.values()), repeats


# ---------------------------------------------------------------- completeness checks


def extra_fields(docs: Iterable[dict[str, Any]], known: frozenset[str]) -> dict[str, int]:
    """Count how many docs carry each field the contract does not know about."""
    counts: Counter[str] = Counter(key for doc in docs for key in doc if key not in known)
    return dict(sorted(counts.items()))


def missing_fields(docs: Iterable[dict[str, Any]], known: frozenset[str]) -> dict[str, int]:
    """Count how many docs lack each known field (e.g. CREs without 'tags')."""
    doc_list = list(docs)
    counts = {key: sum(1 for doc in doc_list if key not in doc) for key in sorted(known)}
    return {key: n for key, n in counts.items() if n}


def extra_fields_by_standard(
    docs: Iterable[dict[str, Any]], known: frozenset[str]
) -> dict[str, dict[str, int]]:
    """Like extra_fields, but split per standard name; standards with none are left out."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc in docs:
        grouped[str(doc.get("name"))].append(doc)
    per = {name: extra_fields(group, known) for name, group in sorted(grouped.items())}
    return {name: fields for name, fields in per.items() if fields}


def doctype_counts(docs: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Count docs per doctype, to spot anything that is not a 'Standard' section."""
    return dict(sorted(Counter(str(doc.get("doctype")) for doc in docs).items()))


def link_type_counts(docs: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Count raw links per 'target doctype / ltype', e.g. 'CRE / Linked To'."""
    counts: Counter[str] = Counter(
        f"{link['document'].get('doctype')} / {link.get('ltype')}"
        for doc in docs
        for link in doc.get("links", [])
    )
    return dict(sorted(counts.items()))


def links_from_sections(docs: Iterable[dict[str, Any]]) -> set[LinkKey]:
    """Return every section→CRE link seen on standard pages as (doc_id, cre_id, ltype)."""
    return {
        (doc["id"], link["document"]["id"], link["ltype"])
        for doc in docs
        for link in doc.get("links", [])
        if is_cre_link(link)
    }


def links_from_cres(cres: Iterable[dict[str, Any]], standards: set[str]) -> set[LinkKey]:
    """Return every CRE→section link seen on all_cres pages as (doc_id, cre_id, ltype).

    Only links to 'Standard' docs of the given standards count, so the two sides of the
    cross-check talk about the same set of standards.
    """
    return {
        (link["document"]["id"], cre["id"], link["ltype"])
        for cre in cres
        for link in cre.get("links", [])
        if link["document"].get("doctype") == STANDARD_DOCTYPE
        and link["document"].get("name") in standards
    }


def standard_of_doc_id(doc_id: str, standards: Iterable[str]) -> str:
    """Return the standard a composite doc id starts with ('ASVS:V1.1.1:...' -> 'ASVS').

    The longest matching name wins, so a name that is a prefix of another cannot steal it.
    """
    matches = [name for name in standards if doc_id.startswith(name + ":")]
    return max(matches, key=len) if matches else ""


def link_cross_check(
    from_sections: set[LinkKey], from_cres: set[LinkKey], standards: list[str]
) -> dict[str, Any]:
    """Compare section→CRE links with CRE→section links, overall and per standard.

    If both sides agree, either source alone is complete; differences are counted per
    standard and link type so they can be explained.
    """
    per_standard: dict[str, dict[str, int]] = {}
    for name in sorted(standards):
        mine_s = {k for k in from_sections if standard_of_doc_id(k[0], standards) == name}
        mine_c = {k for k in from_cres if standard_of_doc_id(k[0], standards) == name}
        per_standard[name] = {
            "from_standard_pages": len(mine_s),
            "from_all_cres": len(mine_c),
            "in_both": len(mine_s & mine_c),
            "only_standard_pages": len(mine_s - mine_c),
            "only_all_cres": len(mine_c - mine_s),
        }
    only_s = from_sections - from_cres
    only_c = from_cres - from_sections
    return {
        "from_standard_pages": len(from_sections),
        "from_all_cres": len(from_cres),
        "in_both": len(from_sections & from_cres),
        "only_standard_pages": len(only_s),
        "only_all_cres": len(only_c),
        "only_standard_pages_by_ltype": dict(sorted(Counter(k[2] for k in only_s).items())),
        "only_all_cres_by_ltype": dict(sorted(Counter(k[2] for k in only_c).items())),
        "only_standard_pages_examples": [list(k) for k in sorted(only_s)[:5]],
        "only_all_cres_examples": [list(k) for k in sorted(only_c)[:5]],
        "per_standard": per_standard,
    }


def csv_parent_pairs(csv_text: str) -> tuple[set[tuple[str, str]], set[str], int]:
    """Read the /cre_csv hierarchy into (parent_id, child_id) pairs.

    Each row fills one of the 'CRE 0'..'CRE 4' columns with 'id|name'; its parent is the
    last row seen one column to the left. Returns the pairs, all CRE ids seen, and the
    number of rows that have anything in the standard|... columns.
    """
    reader = csv.reader(io.StringIO(csv_text))
    header = next(reader)
    depth_columns = [i for i, col in enumerate(header) if col.startswith("CRE ")]
    other_columns = [i for i in range(len(header)) if i not in depth_columns]
    last_at_depth: dict[int, str] = {}
    pairs: set[tuple[str, str]] = set()
    ids: set[str] = set()
    rows_with_standard_data = 0
    for row in reader:
        if any(row[i].strip() for i in other_columns if i < len(row)):
            rows_with_standard_data += 1
        for depth, col in enumerate(depth_columns):
            cell = row[col].strip() if col < len(row) else ""
            if not cell:
                continue
            cre_id = cell.split("|", 1)[0]
            ids.add(cre_id)
            last_at_depth[depth] = cre_id
            if depth > 0 and depth - 1 in last_at_depth:
                pairs.add((last_at_depth[depth - 1], cre_id))
            break
    return pairs, ids, rows_with_standard_data


def api_parent_pairs(topics: Iterable[dict[str, Any]]) -> set[tuple[str, str]]:
    """Return (parent_id, child_id) pairs from normalized topic rows."""
    return {(parent, t["cre_id"]) for t in topics for parent in t["parent_cre_ids"]}
