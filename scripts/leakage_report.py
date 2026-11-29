"""Generate docs/leakage-report.md and results/leakage.json from the processed JSONL data.

Run:  uv run python -m scripts.leakage_report --embedder bge-m3
Test: uv run python -m scripts.leakage_report --embedder fake --data-dir tests/fixtures/tiny \
          --min-sections 2 --output /tmp/r.md --json-output /tmp/l.json --cache-dir /tmp/c

Every number in the report is computed here from the data; nothing is typed by hand.
"""

import argparse
import dataclasses
import json
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from compliance_mapper import config
from compliance_mapper.embedding import BgeM3Embedder, Embedder, FakeEmbedder
from compliance_mapper.leakage import (
    EASY_CASE_STANDARD,
    LEAK_THRESHOLD,
    MIN_MAIN_CASES,
    NGRAM_SIZE,
    VARIANT_EXCLUDED,
    VARIANT_NAME_ONLY,
    VARIANT_NO_EXCLUSION,
    AnalysisResult,
    Recommendation,
    name_echo,
    rank_by_leakage,
    rank_by_name_echo,
    recommend,
    run_analysis,
    score_rows,
)
from compliance_mapper.records import read_sections, read_topics

FAKE_MODEL_NAME = "fake-bag-of-words"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Read the command line; every path has an override so tests can use tmp dirs."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    p.add_argument("--embedder", choices=["bge-m3", "fake"], required=True)
    p.add_argument("--min-sections", type=int, default=50, help="min test cases per standard")
    p.add_argument("--min-main-cases", type=int, default=MIN_MAIN_CASES)
    p.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    p.add_argument("--output", type=Path, default=config.DOCS_DIR / "leakage-report.md")
    p.add_argument("--json-output", type=Path, default=config.RESULTS_DIR / "leakage.json")
    p.add_argument("--cache-dir", type=Path, default=config.PROCESSED_DIR / "leakage_cache")
    return p.parse_args(argv)


def make_embedder(kind: str) -> tuple[Embedder, str]:
    """Create the one embedder for this run and return it with the name used as cache key."""
    if kind == "fake":
        return FakeEmbedder(), FAKE_MODEL_NAME
    model_name = config.embed_model_name()
    return BgeM3Embedder(model_name=model_name, batch_size=config.embed_batch_size()), model_name


def file_date(path: Path) -> str:
    """Return a file's last-modified time as a UTC timestamp string (our 'data date')."""
    stamp = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    return stamp.strftime("%Y-%m-%d %H:%M UTC")


def fmt(value: float | None, digits: int = 3) -> str:
    """Format a number for a table, or 'n/a' when it could not be measured."""
    return "n/a" if value is None else f"{value:.{digits}f}"


def method_text(min_main_cases: int) -> str:
    """Return the plain-English explanation of the method that heads the report."""
    return f"""## What this measures and why

OpenCRE's expert links (`Linked To`) are our answer key: for each section of a standard,
the topics (CREs) it should map to. When we test on standard X, the search index holds,
for every topic, the text built by `build_topic_text(topic, sections, exclude_standard=X)`:
the topic name plus the linked sections of the OTHER standards (OpenCRE topics have no
description). If that text still uses X's wording — because a CRE name echoes X, or
because another standard copied X's sentences — then testing on X partly measures "can
the search find text it was built from", and the score is inflated. This report measures
that, per standard.

**Test cases** follow docs/CONTRACTS.md section 3: sections with non-empty text and at
least one expert link to a topic present in `topics.jsonl`.

**Three versions of the topic text** are compared:

- **excluded** — what the index really holds when testing on X (X's sections removed).
  This is the one that matters.
- **no exclusion** — every linked section kept, including X's own. It shows how inflated
  the test would be without the exclusion rule (it should be high).
- **name only** — just the topic name. It shows how much comes from CRE names alone.

**Word overlap.** Text is lower-cased and split into words of letters and digits.

- A *5-gram* is five consecutive words. Unrelated texts almost never share one, so a
  shared 5-gram is strong evidence of copied wording.
- *5-gram containment* = the share of the section's 5-grams that also appear in the topic
  text. 1.0 means every five-word phrase of the section is in the topic text.
- *5-gram Jaccard* = shared 5-grams / all distinct 5-grams of both texts. It is shown for
  completeness but is small whenever the topic text is much longer than the section, so
  containment is the more meaningful number here.
- Sections with fewer than {NGRAM_SIZE} words (e.g. NIST titles like "AU-2 EVENT LOGGING")
  have no 5-grams; they are counted in the "< 5 words" column and left out of the 5-gram
  averages. For them, *content-word containment* (share of the section's distinct
  non-stopword words found in the topic text) still gives a measure.
- For each section we average over its linked topics ("linked") and separately over all
  other topics ("other"); the table shows the averages over all sections.

**Embedding cosine.** Each section and each topic text is embedded; cosine similarity of
unit vectors is their dot product. *Gap* = mean cosine with linked topics minus mean cosine
with other topics. A big gap means the answer is easy to tell apart. Unlike 5-grams, a high
gap is expected for a good answer key, so it is context, not the leakage score.

**Leakage score (used for the ranking).** Excess 5-gram containment in the excluded
variant: mean 5-gram containment with linked topics minus mean 5-gram containment with
other topics, over cases with 5+ words. Read it as "the share of the section's wording that
the index holds verbatim for the right answer, beyond chance". We chose it because it is
one number, has a plain meaning, measures copying rather than shared meaning, and is
taken on the text the search really sees.

**Recommendation rule** (computed by `compliance_mapper.leakage.recommend`):

1. {EASY_CASE_STANDARD} "leaks" if its leakage score is >= {LEAK_THRESHOLD}. Then its results
   are reported separately as the "easy case" and it is not a candidate for the main test.
   Why {LEAK_THRESHOLD}: the "other topics" baseline is close to 0, so a score of
   {LEAK_THRESHOLD} means about 1 in 20 of a section's five-word phrases sits verbatim in
   the right answer's index text — on average about one copied phrase per typical
   requirement sentence, which gives word-matching search a real head start.
2. The main test standard is the candidate with the LOWEST leakage score among standards
   with at least {min_main_cases} measurable cases (5+ words), so the score and the later
   recall@k rest on enough sentence-like queries. Ties: more cases, then name.
"""


def header_text(command: str, data_dir: Path, analysis: AnalysisResult, now: str) -> list[str]:
    """Return the report header: which command made it, when, and from which data."""
    sections_path = data_dir / "sections.jsonl"
    topics_path = data_dir / "topics.jsonl"
    return [
        "# Leakage report",
        "",
        f"Generated by `{command}` on {now}. Do not edit by hand; re-run the command.",
        "",
        f"- Data: `{sections_path.name}` last modified {file_date(sections_path)}, "
        f"`{topics_path.name}` last modified {file_date(topics_path)}",
        f"- {analysis.n_topics} topics, {analysis.n_sections} sections; standards with at least "
        f"{analysis.min_sections} test cases are analysed ({len(analysis.standards)} standards)",
        f"- Embedding model: `{analysis.model_name}`",
        "",
    ]


def cases_table(analysis: AnalysisResult) -> list[str]:
    """Return the table of case counts, exact copies and the leakage score per standard."""
    lines = [
        "## Cases per standard",
        "",
        "| Standard | cases | < 5 words | measured (5+ words) | topics holding its text "
        "| exact copies in index | leakage score |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in analysis.standards:
        lines.append(
            f"| {r.standard} | {r.n_cases} | {r.n_short_cases} | {r.n_measured_cases} "
            f"| {r.n_topics_changed_by_exclusion} | {r.n_exact_copies} | {fmt(r.leakage_score)} |"
        )
    lines += [
        "",
        "*topics holding its text* = topics whose text changes when this standard is "
        "excluded. *exact copies in index* = cases whose whole text still appears, verbatim, "
        "in a linked topic's excluded text (i.e. another standard has the same sentence).",
        "",
    ]
    return lines


def overlap_table(analysis: AnalysisResult) -> list[str]:
    """Return the word-overlap table: linked / other for each of the three variants."""
    lines = [
        "## Word overlap (linked / other topics)",
        "",
        "| Standard | measure | excluded | no exclusion | name only |",
        "|---|---|---|---|---|",
    ]
    for r in analysis.standards:
        ex, ne, nm = (
            r.overlap[v] for v in (VARIANT_EXCLUDED, VARIANT_NO_EXCLUSION, VARIANT_NAME_ONLY)
        )
        measures = [
            (
                "5-gram containment",
                [(s.containment_linked, s.containment_nonlinked) for s in (ex, ne, nm)],
            ),
            ("5-gram Jaccard", [(s.jaccard_linked, s.jaccard_nonlinked) for s in (ex, ne, nm)]),
            (
                "content-word containment",
                [(s.words_linked, s.words_nonlinked) for s in (ex, ne, nm)],
            ),
        ]
        for label, pairs in measures:
            cells = " | ".join(f"{fmt(linked)} / {fmt(other)}" for linked, other in pairs)
            lines.append(f"| {r.standard} | {label} | {cells} |")
    lines.append("")
    return lines


def cosine_table(analysis: AnalysisResult) -> list[str]:
    """Return the embedding table: mean cosine linked, other and gap per variant."""
    lines = [
        "## Embedding cosine",
        "",
        "| Standard | excl. linked | excl. other | excl. gap | no-excl. gap "
        "| name linked | name other | name gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in analysis.standards:
        ex, ne, nm = (
            r.cosine[v] for v in (VARIANT_EXCLUDED, VARIANT_NO_EXCLUSION, VARIANT_NAME_ONLY)
        )
        lines.append(
            f"| {r.standard} | {fmt(ex.linked)} | {fmt(ex.nonlinked)} | {fmt(ex.gap)} "
            f"| {fmt(ne.gap)} | {fmt(nm.linked)} | {fmt(nm.nonlinked)} | {fmt(nm.gap)} |"
        )
    lines.append("")
    return lines


def ranking_text(analysis: AnalysisResult) -> list[str]:
    """Return the ranked list (most to least leakage) with the worst example cases."""
    by_name = {r.standard: r for r in analysis.standards}
    lines = ["## Ranking: most to least leakage", ""]
    for i, row in enumerate(rank_by_leakage(score_rows(analysis.standards)), start=1):
        lines.append(
            f"{i}. **{row.standard}** — leakage score {fmt(row.leakage_score)} "
            f"({row.n_measured_cases} measured cases)"
        )
        top = by_name[row.standard].top_cases[:3]
        if top:
            examples = ", ".join(f"`{case_id}` ({value:.2f})" for case_id, value in top)
            lines.append(f"   - highest linked 5-gram containment: {examples}")
    lines.append("")
    return lines


def name_echo_text(analysis: AnalysisResult, rec: Recommendation) -> list[str]:
    """Return the name-echo section: the leakage route the 5-gram score cannot see."""
    by_name = {r.standard: r for r in analysis.standards}
    lines = [
        "## Name echo (do CRE names copy a standard's words?)",
        "",
        "*Name echo* = name-only content-word containment with linked topics minus with",
        "other topics: the share of a section's distinct content words that appear in the",
        "NAME of its correct topic, beyond chance. CRE names are almost always shorter than",
        "five words, so the 5-gram leakage score above cannot detect names that echo a",
        "standard. With no topic descriptions, the name is the main way a standard's wording",
        "reaches the index after exclusion, so this is shown as a second leakage signal.",
        "It is not used by the recommendation rule (which was fixed before seeing data).",
        "",
        "| Standard | name echo | name-only cosine gap |",
        "|---|---:|---:|",
    ]
    for standard, echo in rank_by_name_echo(analysis.standards):
        cos = by_name[standard].cosine[VARIANT_NAME_ONLY]
        lines.append(f"| {standard} | {fmt(echo)} | {fmt(cos.gap)} |")
    easy = by_name.get(EASY_CASE_STANDARD)
    main = by_name.get(rec.main_standard) if rec.main_standard else None
    if easy is not None and main is not None and main is not easy:
        e, m = name_echo(easy), name_echo(main)
        if e is not None and m is not None and m > 0:
            lines += [
                "",
                f"- {EASY_CASE_STANDARD} name echo {e:.3f} vs main standard "
                f"{main.standard} {m:.3f}: {e / m:.1f}x.",
            ]
    lines.append("")
    return lines


def recommendation_text(rec: Recommendation) -> list[str]:
    """Return the recommendation section, written from the Recommendation record."""
    lines = ["## Recommendation", ""]
    if rec.main_standard:
        lines.append(
            f"- **Main test standard: {rec.main_standard}** "
            f"(leakage score {fmt(rec.main_score)}, lowest among eligible standards)."
        )
    else:
        lines.append("- **Main test standard: none qualifies** (see notes).")
    lines.append(f"- Eligible standards, lowest leakage first: {', '.join(rec.eligible) or 'none'}")
    if rec.easy_case_leaks:
        lines.append(
            f"- **{rec.easy_case_standard} leaks**: report it separately as the easy case."
        )
    elif rec.easy_case_leaks is False:
        lines.append(f"- {EASY_CASE_STANDARD} does not leak by this rule.")
    lines += [f"- Note: {note}" for note in rec.notes]
    lines.append("")
    return lines


def cost_text(analysis: AnalysisResult, load_seconds: float) -> list[str]:
    """Return the run-cost section: time and memory, so the 8 GB budget can be checked."""
    mps = "n/a" if analysis.mps_allocated_mb is None else f"{analysis.mps_allocated_mb:.0f} MB"
    return [
        "## Run cost",
        "",
        f"- Model load: {load_seconds:.1f} s; analysis: {analysis.wall_seconds:.1f} s "
        f"(of which embedding, incl. cache reads: {analysis.embed_seconds:.1f} s)",
        f"- Texts embedded this run: {analysis.n_texts_embedded}; cache hits: "
        f"{analysis.n_texts_cached}",
        f"- Peak RSS: {analysis.peak_rss_mb:.0f} MB; MPS driver memory at end: {mps}",
        "",
    ]


def render_report(
    command: str,
    data_dir: Path,
    analysis: AnalysisResult,
    rec: Recommendation,
    load_seconds: float,
    min_main_cases: int,
    now: str,
) -> str:
    """Assemble the full markdown report from the analysis results."""
    lines = header_text(command, data_dir, analysis, now)
    lines += method_text(min_main_cases).splitlines() + [""]
    lines += cases_table(analysis)
    lines += overlap_table(analysis)
    lines += cosine_table(analysis)
    lines += ranking_text(analysis)
    lines += name_echo_text(analysis, rec)
    lines += recommendation_text(rec)
    lines += cost_text(analysis, load_seconds)
    return "\n".join(lines)


def to_json(
    command: str, analysis: AnalysisResult, rec: Recommendation, load_seconds: float, now: str
) -> dict[str, Any]:
    """Collect the raw numbers into one dict for results/leakage.json."""
    return {
        "command": command,
        "generated_at": now,
        "settings": {
            "ngram_size": NGRAM_SIZE,
            "leak_threshold": LEAK_THRESHOLD,
            "easy_case_standard": EASY_CASE_STANDARD,
        },
        "model_load_seconds": round(load_seconds, 2),
        "analysis": dataclasses.asdict(analysis),
        "ranking": [dataclasses.asdict(r) for r in rank_by_leakage(score_rows(analysis.standards))],
        "recommendation": dataclasses.asdict(rec),
        "name_echo": dict(rank_by_name_echo(analysis.standards)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Load the data, run the analysis once, write the markdown report and the JSON."""
    args = parse_args(argv)
    shown = list(argv) if argv is not None else sys.argv[1:]
    command = " ".join(["uv run python -m scripts.leakage_report", *shown])
    topics = read_topics(args.data_dir / "topics.jsonl")
    sections = read_sections(args.data_dir / "sections.jsonl")

    load_start = time.perf_counter()
    embedder, model_name = make_embedder(args.embedder)
    load_seconds = time.perf_counter() - load_start

    analysis = run_analysis(
        topics,
        sections,
        embedder,
        model_name,
        args.cache_dir,
        config.embed_batch_size(),
        args.min_sections,
    )
    rec = recommend(score_rows(analysis.standards), min_cases=args.min_main_cases)
    now = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M UTC")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        render_report(command, args.data_dir, analysis, rec, load_seconds, args.min_main_cases, now)
        + "\n",
        encoding="utf-8",
    )
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    payload = to_json(command, analysis, rec, load_seconds, now)
    args.json_output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.output} and {args.json_output}")
    print(f"recommendation: main={rec.main_standard} easy_case={rec.easy_case_standard}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
