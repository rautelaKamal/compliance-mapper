"""Why auto-accept missed its target: retrieval recall@10 or model overconfidence?

Run: uv run python -m scripts.diagnose_verifier

Reads the scored step-4 answers from the cache (no API call, no new dev-trials.log line:
this is analysis of a run that is already scored, not a new run) and writes
docs/verifier-diagnosis.md. It uses the same items, the same final order and the same
auto-accept rule as scripts.verify_candidates, so every number here matches the scored
run.

Definitions, in plain words:
- "gold in the top 10": at least one of the case's gold topics is among the 10
  candidates the LLM was shown. If not, no candidate can be right, so an auto-accept is
  always wrong, whatever the model says.
- a "wrong auto-accept": the #1 after verification is auto-accepted (verdict match AND
  confidence >= threshold) but is not a gold topic.
- calibration: for every judgement with verdict "match", the stated confidence next to
  how often that candidate really is a gold topic.
"""

from collections import Counter
from typing import Any

from compliance_mapper import config
from compliance_mapper.llm_cache import read_cached
from compliance_mapper.llm_client import MODELS
from compliance_mapper.verifier import (
    PRECISION_TARGET,
    THRESHOLD_GRID,
    is_accepted,
    wilson_interval,
    with_cre_ids,
)
from scripts.cache_candidates import STANDARDS
from scripts.verify_candidates import SCORED_PROVIDER, build_items, judge_case

OUT = config.DOCS_DIR / "verifier-diagnosis.md"
SPLIT_THRESHOLDS = (0.5, 0.9)  # the two thresholds the owner asked to split
BUCKETS = ((0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0))


def case_rows() -> list[dict[str, Any]]:
    """One row per DEV case: gold, shown ids, the #1 judgement and every judgement.

    Built from the cached scored answers with the scored run's own functions
    (build_items, judge_case), so nothing is re-derived differently.
    """
    model = MODELS[SCORED_PROVIDER]
    rows = []
    for standard in STANDARDS:
        for item in build_items(standard, SCORED_PROVIDER, model):
            judged = judge_case(item)
            record = read_cached(item["path"])
            if record is None or judged["failure"]:
                raise SystemExit(f"{item['row']['case_id']}: no usable cached answer")
            gold = set(item["row"]["gold_cre_ids"])
            rows.append(
                {
                    "case_id": item["row"]["case_id"],
                    "gold": gold,
                    "gold_in_top10": bool(gold & set(item["shown_ids"])),
                    "top": judged["top"],
                    "judgements": with_cre_ids(record["parsed"]["judgements"], item["labels"]),
                }
            )
    return rows


def top_is_gold(row: dict[str, Any]) -> bool:
    """True if the #1 after verification is one of the case's gold topics."""
    return bool(row["top"]["cre_id"] in row["gold"])


def precision_cell(correct: int, accepted: int) -> str:
    """'0.4500 [0.381, 0.521] (85/189)', or '—' if nothing was accepted."""
    if accepted == 0:
        return "— (0 accepted)"
    low, high = wilson_interval(correct, accepted)
    return f"{correct / accepted:.4f} [{low:.3f}, {high:.3f}] ({correct}/{accepted})"


def split_wrong(rows: list[dict[str, Any]], threshold: float) -> dict[str, int]:
    """Accepted, correct and wrong auto-accepts, the wrong ones split by gold in top 10."""
    accepted = [r for r in rows if is_accepted(r["top"], threshold)]
    wrong = [r for r in accepted if not top_is_gold(r)]
    return {
        "accepted": len(accepted),
        "correct": len(accepted) - len(wrong),
        "wrong": len(wrong),
        "wrong_gold_shown": sum(r["gold_in_top10"] for r in wrong),
        "wrong_gold_not_shown": sum(not r["gold_in_top10"] for r in wrong),
    }


def restricted_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Auto-accept on the cases whose gold was shown, at every grid threshold."""
    shown = [r for r in rows if r["gold_in_top10"]]
    out = []
    for threshold in THRESHOLD_GRID:
        accepted = [r for r in shown if is_accepted(r["top"], threshold)]
        correct = sum(top_is_gold(r) for r in accepted)
        low = wilson_interval(correct, len(accepted))[0] if accepted else None
        out.append(
            {
                "threshold": threshold,
                "n": len(shown),
                "accepted": len(accepted),
                "correct": correct,
                "low": low,
            }
        )
    return out


def bucket_of(confidence: float) -> tuple[float, float]:
    """The calibration bucket [low, high) holding confidence; 1.0 goes in the last one."""
    for low, high in BUCKETS:
        if low <= confidence < high:
            return low, high
    return BUCKETS[-1]


def calibration(judgements: list[tuple[float, bool]]) -> list[dict[str, Any]]:
    """Per confidence bucket: count, mean stated confidence, share that really is gold."""
    out = []
    for low, high in BUCKETS:
        inside = [(c, ok) for c, ok in judgements if bucket_of(c) == (low, high)]
        if not inside:
            continue
        hits = sum(ok for _c, ok in inside)
        out.append(
            {
                "bucket": f"[{low:.1f}, {high:.1f})" if high < 1.0 else f"[{low:.1f}, 1.0]",
                "n": len(inside),
                "mean_conf": sum(c for c, _ok in inside) / len(inside),
                "hits": hits,
            }
        )
    return out


def match_judgements(rows: list[dict[str, Any]]) -> list[tuple[float, bool]]:
    """(confidence, is gold) for every "match" judgement of every shown candidate."""
    return [
        (float(j["confidence"]), j["cre_id"] in r["gold"])
        for r in rows
        for j in r["judgements"]
        if j["verdict"] == "match"
    ]


def top_match_judgements(rows: list[dict[str, Any]]) -> list[tuple[float, bool]]:
    """(confidence, #1 is gold) for every case whose #1 has verdict "match"."""
    return [
        (float(r["top"]["confidence"]), top_is_gold(r))
        for r in rows
        if r["top"]["verdict"] == "match"
    ]


def verdict_table(rows: list[dict[str, Any]]) -> list[tuple[str, int, int]]:
    """(verdict, judgements, of which gold) over every shown candidate."""
    total: Counter[str] = Counter()
    gold: Counter[str] = Counter()
    for r in rows:
        for j in r["judgements"]:
            total[j["verdict"]] += 1
            gold[j["verdict"]] += j["cre_id"] in r["gold"]
    return [(v, total[v], gold[v]) for v in ("match", "related", "no_match")]


def calibration_lines(table: list[dict[str, Any]], what: str) -> list[str]:
    """A Markdown calibration table."""
    lines = [
        f"| confidence | {what} | mean stated confidence | actually gold [95% Wilson CI] |",
        "|---|---:|---:|---|",
    ]
    for b in table:
        lines.append(
            f"| {b['bucket']} | {b['n']} | {b['mean_conf']:.3f} | "
            f"{precision_cell(b['hits'], b['n'])} |"
        )
    return lines


def facts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The few numbers the conclusion quotes."""
    shown = [r for r in rows if r["gold_in_top10"]]
    not_shown = [r for r in rows if not r["gold_in_top10"]]
    return {
        "n": len(rows),
        "shown": len(shown),
        "not_shown": len(not_shown),
        "top1_gold_when_shown": sum(top_is_gold(r) for r in shown),
        "match_when_not_shown": sum(r["top"]["verdict"] == "match" for r in not_shown),
        "match09_when_not_shown": sum(is_accepted(r["top"], 0.9) for r in not_shown),
        "split": {t: split_wrong(rows, t) for t in SPLIT_THRESHOLDS},
        "restricted": restricted_rows(rows),
    }


def conclusion(f: dict[str, Any]) -> str:
    """The one-paragraph answer, with every number filled in from f.

    Written after the tables were computed (2026-12-03); the wording states what these
    numbers show, and the numbers themselves are filled in here, never typed.
    """
    s05, s09 = f["split"][0.5], f["split"][0.9]
    r09 = next(r for r in f["restricted"] if r["threshold"] == 0.9)
    low09, high09 = wilson_interval(r09["correct"], r09["accepted"])
    return (
        f'**Mainly retrieval recall@10, made worse by a model that never says "none of '
        f'these".** The gold topic was among the 10 candidates in only {f["shown"]} of '
        f"{f['n']} cases. Most wrong auto-accepts come from the other {f['not_shown']}, "
        f"where no candidate could be right: {s05['wrong_gold_not_shown']} of "
        f"{s05['wrong']} at threshold 0.5, and {s09['wrong_gold_not_shown']} of "
        f"{s09['wrong']} at 0.9. The model does not flag those cases. In "
        f"{f['match_when_not_shown']} of the {f['not_shown']} it still called its #1 a "
        f'"match", {f["match09_when_not_shown"]} of them with confidence >= 0.9. That is '
        f"why the stated confidence is far above the real hit rate in the calibration "
        f"table. When the gold was shown, the model does well. Its #1 is gold in "
        f"{f['top1_gold_when_shown']} of those {f['shown']} cases, and at threshold 0.9 "
        f"auto-accept precision is {r09['correct'] / r09['accepted']:.3f} "
        f"[{low09:.3f}, {high09:.3f}] ({r09['correct']}/{r09['accepted']}), above the "
        f"{PRECISION_TARGET:.2f} target. That subset cannot be selected in practice, "
        f"because nobody knows in advance whether the gold was shown, so it is a diagnosis "
        f"and not a usable threshold. It is also measured on the same DEV cases. So the "
        f"bigger lever is getting the gold into the top 10. The second lever is letting "
        f"the model answer that none of the candidates fits, so a missing gold is sent "
        f"to review instead of being called a match."
    )


def render(rows: list[dict[str, Any]]) -> str:
    """The whole Markdown document."""
    f = facts(rows)
    model = MODELS[SCORED_PROVIDER]
    lines = [
        "# Step 4 diagnosis: why auto-accept missed 0.70",
        "",
        "_Generated by `uv run python -m scripts.diagnose_verifier` from the cached scored "
        f"answers of step 4 ({SCORED_PROVIDER} `{model}`, combined DEV). Do not edit by "
        "hand. Analysis only: no API call and no new line in `results/dev-trials.log`._",
        "",
        "The step-4 threshold table (`docs/ABLATION.md`) shows auto-accept precision far "
        f"below its {PRECISION_TARGET:.2f} target at every threshold. This page asks why: "
        "is the right topic missing from the 10 candidates (retrieval), or does the model "
        'say a confident "match" when it should not (overconfidence)? Auto-accept = the #1 '
        "after verification has verdict match AND confidence >= threshold; it is correct "
        'if it is a gold topic. A case\'s gold is "in the top 10" if at least one gold '
        "topic was among the 10 candidates shown to the model; if none was, an auto-accept "
        "is always wrong. Wilson 95% CIs, as in the threshold table.",
        "",
        f"Combined DEV: {f['n']} cases; gold in the top 10 for {f['shown']}, not for "
        f"{f['not_shown']}.",
        "",
        "## Wrong auto-accepts: was the gold among the 10 candidates?",
        "",
        "| threshold | auto-accepted | correct | wrong | wrong, gold in top 10 "
        "| wrong, gold NOT in top 10 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for t in SPLIT_THRESHOLDS:
        s = f["split"][t]
        lines.append(
            f"| {t} | {s['accepted']} | {s['correct']} | {s['wrong']} | "
            f"{s['wrong_gold_shown']} | {s['wrong_gold_not_shown']} |"
        )
    lines += [
        "",
        "## Precision only on cases whose gold was in the top 10",
        "",
        f"The {f['shown']} cases where a right answer was available. Coverage = accepted / "
        f"{f['shown']}.",
        "",
        "| threshold | auto-accepted | coverage | precision [95% Wilson CI] |",
        "|---:|---:|---:|---|",
    ]
    for r in f["restricted"]:
        lines.append(
            f"| {r['threshold']} | {r['accepted']} | {r['accepted'] / r['n']:.4f} | "
            f"{precision_cell(r['correct'], r['accepted'])} |"
        )
    lines += [
        "",
        "## Calibration: stated confidence vs how often it is right",
        "",
        'Every **"match"** judgement of every shown candidate (a case can have several). '
        'The prompt defines confidence as "your probability, from 0 to 1, that an expert '
        'would link the requirement to this topic", so a calibrated model would be right '
        "about as often as it says.",
        "",
        *calibration_lines(calibration(match_judgements(rows)), '"match" judgements'),
        "",
        'Only the **#1 after verification**, for the cases where it is a "match" (the '
        "judgement auto-accept looks at):",
        "",
        *calibration_lines(calibration(top_match_judgements(rows)), "cases"),
        "",
        'Every judgement by verdict (no confidence buckets: for "related" and '
        '"no_match" the model reads confidence as how sure it is of the verdict, see the '
        "seventh amendment in `docs/ABLATION.md`):",
        "",
        "| verdict | judgements | of which gold [95% Wilson CI] |",
        "|---|---:|---|",
        *[f"| {v} | {n} | {precision_cell(g, n)} |" for v, n, g in verdict_table(rows)],
        "",
        "## Conclusion",
        "",
        conclusion(f),
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    """Read the cached answers, compute the tables, write docs/verifier-diagnosis.md."""
    rows = case_rows()
    OUT.write_text(render(rows), encoding="utf-8")
    print(f"wrote {OUT} ({len(rows)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
