"""Diagnose step 3: pool cases the reranker pushed out of the top 5 (no new runs).

Run: uv run python -m scripts.diagnose_rerank   (writes docs/rerank-diagnosis.md)

Reads the saved DEV result files of step 1b and step 3 for ISO 27001 and CWE. A case is
listed if its gold topic was in the top 5 at step 1b but not in the top 5 after
re-ranking. Ten are shown: best step-1b rank first, then case id. For each: the query,
the gold topic's text exactly as the reranker saw it (the index text with the case's
standard held out), the gold's rank at step 1b and after re-ranking, and the topic the
reranker put first. The step-3 files keep only the top 10; the gold's exact re-ranked
position (1-50) comes from the full reranker scores saved by
`scripts.rerank_candidates --scores-only`, used only if that re-run was verified to
reproduce the step-3 top 10. Without them it is reported as "> 10 (not saved)".
"""

import json
from dataclasses import replace
from typing import Any

from compliance_mapper import config
from compliance_mapper.records import Section, read_jsonl, read_sections, read_topics
from compliance_mapper.rerank import reranker_ranking
from compliance_mapper.restricted import OMITTED, public_id, public_text
from compliance_mapper.topic_text import build_topic_text, sections_by_topic

POOL = {
    "ISO 27001": (
        "w2_dev_s1b_hybrid-rrf60-fts-title_iso-27001",
        "w2_dev_s3_rerank-base-top50_iso-27001",
    ),
    "CWE": ("w2_dev_s1b_hybrid-rrf60-fts-title_cwe", "w2_dev_s3_rerank-base-top50_cwe"),
}
N_SHOWN = 10
SHORT_CHARS = 80
ALL_RUNS = {
    "NIST 800-53 v5": (
        "w2_dev_s1b_hybrid-rrf60-fts-title_nist",
        "w2_dev_s3_rerank-base-top50_nist-800-53-v5",
    ),
    **POOL,
}
# Step 3b (RRF of the step-1b rank and the reranker rank): its #1 picks get the same
# short-text check. Shown as "not run" until scripts.fuse_rerank has written these files.
S3B_RUNS = {
    "NIST 800-53 v5": "w2_dev_s3b_rrf-1b-rerank_nist-800-53-v5",
    "ISO 27001": "w2_dev_s3b_rrf-1b-rerank_iso-27001",
    "CWE": "w2_dev_s3b_rrf-1b-rerank_cwe",
}
TEXT_CHARS = 500


def load_cases(run_name: str) -> dict[str, dict[str, Any]]:
    """Read a result file's cases keyed by case_id."""
    data = json.loads((config.RESULTS_DIR / f"{run_name}.json").read_text(encoding="utf-8"))
    return {c["case_id"]: c for c in data["cases"]}


def rank_of(case: dict[str, Any], cre_id: str) -> int | None:
    """1-based position of a topic in a case's saved top-10 list, or None if absent."""
    ids = [r[0] for r in case["retrieved"]]
    return ids.index(cre_id) + 1 if cre_id in ids else None


def first_gold(case: dict[str, Any]) -> str:
    """The gold topic that appears first in this case's list (the one that was the hit)."""
    ids = [r[0] for r in case["retrieved"]]
    gold: str = next(c for c in ids if c in case["gold_cre_ids"])
    return gold


def full_rerank_ranks(standard: str) -> dict[str, list[str]] | None:
    """Each case's 50 candidates in reranker order, from the verified saved scores.

    reranker_ranking sorts by score with ties by cre_id, exactly as step 3 ordered them.
    Returns None if the scores were not saved or not verified against step 3.
    """
    from scripts.cache_candidates import slug_of
    from scripts.rerank_candidates import scores_dir

    folder = scores_dir(50)
    meta = folder / "meta.json"
    if not meta.exists() or not json.loads(meta.read_text())["verified_against_step3"]:
        return None
    return {
        r["case_id"]: reranker_ranking([(c, float(x)) for c, x in r["scores"]])
        for r in read_jsonl(folder / f"{slug_of(standard)}.jsonl")
    }


def pushed_out(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """True if a gold topic was in the top 5 before and no gold topic is in the top 5 after."""
    hit_before = before["first_hit_rank"] is not None and before["first_hit_rank"] <= 5
    hit_after = after["first_hit_rank"] is not None and after["first_hit_rank"] <= 5
    return hit_before and not hit_after


def short(text: str, n: int = TEXT_CHARS) -> str:
    """One-line preview of a text for a table cell: newlines shown as ' / ', cut at n chars."""
    flat = text.replace("|", "\\|").replace("\n", " / ")
    return flat if len(flat) <= n else flat[:n] + " …"


def public_sections(sections: list[Section]) -> list[Section]:
    """The same sections, with each restricted standard's text replaced by OMITTED.

    Topic texts built from these can be printed in a committed doc (restricted.py); the
    character counts in the doc still come from the real texts.
    """
    return [replace(s, section_text=public_text(s.standard_name, s.section_text)) for s in sections]


def short_share(ids: list[str], texts: dict[str, str]) -> str:
    """Share of the given topics whose index text is at most SHORT_CHARS characters."""
    n_short = sum(1 for c in ids if len(texts[c]) <= SHORT_CHARS)
    return f"{n_short / len(ids):.2f} ({n_short}/{len(ids)})"


def length_rows(topics: list[Any], grouped: dict[str, Any]) -> list[str]:
    """Measured over ALL DEV cases: how often the #1 topic's index text is short.

    Compares the step-1b #1, the re-ranked #1 (step 3), the step-3b #1 (RRF of the two
    rankings) and all 50 cached candidates (the base rate). If a step's #1 is short much
    more often than candidates are, that step prefers short topic texts regardless of the
    query.
    """
    from scripts.cache_candidates import CANDIDATE_DIR, slug_of

    rows = []
    for standard, (run_1b, run_3) in ALL_RUNS.items():
        texts = {t.cre_id: build_topic_text(t, grouped.get(t.cre_id, []), standard) for t in topics}
        before, after = load_cases(run_1b), load_cases(run_3)
        cand = [
            c
            for r in read_jsonl(CANDIDATE_DIR / f"{slug_of(standard)}.jsonl")
            for c, _ in r["candidates"]
        ]

        top_1b = [c["retrieved"][0][0] for c in before.values()]
        top_3 = [c["retrieved"][0][0] for c in after.values()]
        cell_3b = "not run"
        if (config.RESULTS_DIR / f"{S3B_RUNS[standard]}.json").exists():
            top_3b = [c["retrieved"][0][0] for c in load_cases(S3B_RUNS[standard]).values()]
            cell_3b = short_share(top_3b, texts)
        rows.append(
            f"| {standard} | {short_share(cand, texts)} | {short_share(top_1b, texts)} "
            f"| {short_share(top_3, texts)} | {cell_3b} |"
        )
    return rows


def main() -> int:
    """Find the pushed-out pool cases and write the diagnosis document."""
    topics = read_topics(config.TOPICS_JSONL)
    names = {t.cre_id: t.name for t in topics}
    grouped = sections_by_topic(read_sections(config.SECTIONS_JSONL))
    found = []
    counts = {}
    for standard, (run_1b, run_3) in POOL.items():
        before, after = load_cases(run_1b), load_cases(run_3)
        texts = {t.cre_id: build_topic_text(t, grouped.get(t.cre_id, []), standard) for t in topics}
        shown_texts = {
            t.cre_id: build_topic_text(t, public_sections(grouped.get(t.cre_id, [])), standard)
            for t in topics
        }
        full = full_rerank_ranks(standard)
        hits_1b = [
            cid for cid, c in before.items() if c["first_hit_rank"] and c["first_hit_rank"] <= 5
        ]
        out = [cid for cid in before if pushed_out(before[cid], after[cid])]
        counts[standard] = (len(before), len(hits_1b), len(out))
        for cid in out:
            gold = first_gold(before[cid])
            top1 = after[cid]["retrieved"][0][0]
            found.append(
                {
                    "case_id": cid,
                    "gold": gold,
                    "rank_1b": before[cid]["first_hit_rank"],
                    "rank_rerank": (
                        full[cid].index(gold) + 1 if full else rank_of(after[cid], gold)
                    ),
                    "gold_chars": len(texts[gold]),
                    "gold_text": shown_texts[gold],
                    "top1": top1,
                    "top1_chars": len(texts[top1]),
                    "top1_text": shown_texts[top1],
                    "top1_rank_1b": rank_of(before[cid], top1),
                }
            )
    found.sort(key=lambda f: (f["rank_1b"], f["case_id"]))
    shown = found[:N_SHOWN]
    sections = {
        f"{s.standard_name}:{s.section_id}": s.section_text
        for s in read_sections(config.SECTIONS_JSONL)
    }

    lines = [
        "# Step 3 diagnosis: pool cases the reranker pushed out of the top 5",
        "",
        "_Generated by `uv run python -m scripts.diagnose_rerank` from the saved step-1b and "
        "step-3 DEV result files; no model was run. Do not edit by hand._",
        "",
        "| standard | DEV cases | gold in top 5 at step 1b | of those, gold out of top 5 "
        "after re-ranking |",
        "|---|---:|---:|---:|",
        *[f"| {s} | {n} | {h} | {o} |" for s, (n, h, o) in counts.items()],
        "",
        f"## Measured over all DEV cases: share of #1 topics whose index text is <= "
        f"{SHORT_CHARS} characters",
        "",
        "| standard | all 50 candidates (base rate) | #1 at step 1b | #1 after re-ranking "
        "(step 3) | #1 at step 3b (RRF of 1b and reranker ranks) |",
        "|---|---:|---:|---:|---:|",
        *length_rows(topics, grouped),
        "",
        f"Shown: {len(shown)} of {len(found)} pushed-out cases, best step-1b rank first, then "
        "case id. 'Gold text' is the topic's index text with the case's standard held out "
        f"(what the reranker read), first {TEXT_CHARS} characters. 'After re-ranking' is "
        "the gold's position among the 50 candidates (from the verified saved scores). "
        f"Text of ISO 27001, Cloud Controls Matrix and ETSI is shown as `{OMITTED}` "
        "(compliance_mapper/restricted.py); character counts are of the real text.",
        "",
    ]
    for i, f in enumerate(shown, start=1):
        rerank_rank = f["rank_rerank"] if f["rank_rerank"] else "> 10 (not saved)"
        top1_before = f["top1_rank_1b"] if f["top1_rank_1b"] else "> 10"
        standard, section_id = f["case_id"].split(":", 1)
        lines += [
            f"## {i}. `{standard}:{public_id(standard, section_id)}`",
            "",
            f"- **Query:** {public_text(standard, sections[f['case_id']])}",
            f"- **Gold:** {names[f['gold']]} ({f['gold']}) — step 1b rank **{f['rank_1b']}**, "
            f"after re-ranking **{rerank_rank}**",
            f"- **Gold text** ({f['gold_chars']} chars): {short(f['gold_text'])}",
            f"- **Reranker's #1:** {names[f['top1']]} ({f['top1']}), step 1b rank {top1_before}",
            f"- **#1 text** ({f['top1_chars']} chars): {short(f['top1_text'], 300)}",
            "",
        ]
    out_path = config.DOCS_DIR / "rerank-diagnosis.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
