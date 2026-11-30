"""Show what the verifier prompt's id stripping does, on the real DEV prompts (no calls).

Run: uv run python -m scripts.show_id_stripping

Prints the per-standard counts (the same as the dry run) and 10 before/after examples:
4 NIST, 3 ISO 27001 and 3 CWE cases. Examples are picked in case order, preferring a
kind of id, or a position in the line, not shown yet, so every kind appears. Only the
lines that change are shown (a long line by its end, where the id is); a line that was
only an id is shown as dropped.
"""

from typing import Any

from compliance_mapper.llm_client import MODELS
from compliance_mapper.prompt_ids import strip_line
from compliance_mapper.verifier import LABELS
from scripts.cache_candidates import STANDARDS
from scripts.rerank_candidates import topic_texts_for
from scripts.verify_candidates import SCORED_PROVIDER, build_items, print_id_stripping

QUOTA = {"NIST 800-53 v5": 4, "ISO 27001": 3, "CWE": 3}
SEEN_SHAPES: set[str] = set()  # id kind + position already shown, across all standards


def changed_texts(item: dict[str, Any], texts: dict[str, str]) -> list[dict[str, Any]]:
    """Each text of one case (query, candidates A..J) that loses at least one id."""
    found = []
    sources = [("query", item["row"]["query_text"])]
    sources += [(f"candidate {LABELS[i]}", texts[c]) for i, c in enumerate(item["shown_ids"])]
    for where, text in sources:
        lines = []
        for line in text.split("\n"):
            after, removed = strip_line(line)
            if removed:
                lines.append((line, after, removed))
        if lines:
            kinds = {
                shape(before, kind, ident)
                for before, _, removed in lines
                for kind, ident in removed
            }
            found.append(
                {
                    "case": item["row"]["case_id"],
                    "where": where,
                    "lines": lines,
                    "kinds": kinds,
                    "text": text,
                }
            )
    return found


def shape(line: str, kind: str, ident: str) -> str:
    """The id's kind plus where it sits in its line, used only to pick varied examples."""
    bare = line.strip()
    if bare == ident:
        where = "whole line"
    elif bare.startswith(ident):
        where = "line start"
    elif bare.endswith(ident):
        where = "line end"
    else:
        where = "mid-line"
    return f"{kind} / {where}"


def clip(line: str, n: int = 200) -> str:
    """A line for display: whole if short, else its last n characters (where ids sit)."""
    return line if len(line) <= n else "…" + line[-n:]


def pick(candidates: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """n examples, in order, first those that show a kind of id not shown yet."""
    chosen: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    for prefer_new in (True, False):
        for c in candidates:
            if len(chosen) == n:
                return chosen
            if c in chosen or c["text"] in seen_texts:
                continue
            if prefer_new and not c["kinds"] - SEEN_SHAPES:
                continue
            chosen.append(c)
            SEEN_SHAPES.update(c["kinds"])
            seen_texts.add(c["text"])
    return chosen


def show(example: dict[str, Any], number: int) -> None:
    """Print one example's changed lines, before and after."""
    print(f"\n{number}. {example['case']} - {example['where']}")
    for before, after, removed in example["lines"]:
        ids = ", ".join(f"{ident} ({kind})" for kind, ident in removed)
        print(f"   before: {clip(before)!r}")
        print(f"   after:  {clip(after)!r}" if after is not None else "   after:  (line dropped)")
        print(f"   ids:    {ids}")


def main() -> int:
    """Counts per standard, then the 10 examples."""
    model = MODELS[SCORED_PROVIDER]
    all_items = []
    examples = []
    for standard in STANDARDS:
        items = build_items(standard, SCORED_PROVIDER, model)
        all_items += items
        texts = topic_texts_for(standard)
        pool = [c for it in items for c in changed_texts(it, texts)]
        examples += pick(pool, QUOTA[standard])
    print_id_stripping(all_items)
    for number, example in enumerate(examples, start=1):
        show(example, number)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
