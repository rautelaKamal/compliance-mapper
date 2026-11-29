"""Measure how much a test standard's wording leaks into the topic text we search over.

OpenCRE's expert links are our answer key. If the text the index holds for a topic was
written with standard X's wording, then testing on X partly measures "can the search find
text it was built from", and the score is inflated. We measure that in two ways:

1. Word overlap: how many of a section's 5-word phrases (5-grams) appear verbatim in the
   text of the topic it is linked to, compared with unrelated topics. Short sections
   (titles with fewer than 5 words) have no 5-grams, so we also measure overlap of single
   content words (stopwords removed).
2. Embedding cosine: how much closer a section's vector is to its linked topics than to
   the other topics.

Each is measured on three versions of the topic text:
- "excluded": what the index really holds when testing on X (X's own sections removed);
- "no_exclusion": every linked section kept, including X's own (shows why we exclude);
- "name_only": just the topic name (shows how much comes from the CRE names alone).
"""

import hashlib
import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from compliance_mapper.embedding import Embedder
from compliance_mapper.memory import mps_allocated_mb, peak_rss_mb
from compliance_mapper.records import Section, Topic
from compliance_mapper.topic_text import build_topic_text, sections_by_topic

NGRAM_SIZE = 5

# Recommendation rule settings (see recommend()).
MIN_MAIN_CASES = 100  # a main test standard needs at least this many measurable cases
LEAK_THRESHOLD = 0.05  # leakage score at or above this means "this standard leaks"
EASY_CASE_STANDARD = "ASVS"  # OpenCRE was historically built around ASVS

VARIANT_EXCLUDED = "excluded"
VARIANT_NO_EXCLUSION = "no_exclusion"
VARIANT_NAME_ONLY = "name_only"
VARIANTS = (VARIANT_EXCLUDED, VARIANT_NO_EXCLUSION, VARIANT_NAME_ONLY)

# Small hand-written list of English function words. They carry no topic meaning, so
# sharing them says nothing about copied wording.
STOPWORD_TEXT = """
a about above after again all also am an and any are as at be been before being below
between both but by can could did do does doing down during each either etc few for from
further had has have having he her here hers him his how i if in into is it its itself
just may me might more most must my no nor not of off on once only or other our ours out
over own per same shall she should so some such than that the their theirs them then there
these they this those through to too under until up upon us use used using very via was we
were what when where whether which while who whom why will with within without would you
your
"""
STOPWORDS = frozenset(STOPWORD_TEXT.split())


# ---------------------------------------------------------------------------
# Word overlap: small pure functions
# ---------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    """Split text into lowercase words made of letters and digits.

    Punctuation is dropped, so "AU-2 EVENT LOGGING" becomes ["au", "2", "event",
    "logging"]. Same rule as FakeEmbedder, so both measures agree on what a word is.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


def word_ngrams(tokens: Sequence[str], n: int = NGRAM_SIZE) -> set[str]:
    """Return the set of n consecutive words (joined by spaces) in a token list.

    A text with fewer than n words has no n-grams and gives an empty set. We use 5-grams
    because two unrelated texts almost never share five words in a row, so a shared
    5-gram is a strong sign of copied wording.
    """
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def text_ngrams(text: str, n: int = NGRAM_SIZE) -> set[str]:
    """Return the n-grams of every line of a text, combined.

    Topic text is several section texts joined by newlines; working line by line avoids
    inventing phrases that run across the end of one section and the start of the next.
    """
    grams: set[str] = set()
    for line in text.split("\n"):
        grams |= word_ngrams(tokenize(line), n)
    return grams


def content_words(tokens: Iterable[str]) -> set[str]:
    """Return the distinct words that carry meaning: not a stopword, not a single char.

    Used for short sections that have no 5-grams, so they can still be measured.
    """
    return {t for t in tokens if len(t) > 1 and t not in STOPWORDS}


def jaccard(a: set[str] | frozenset[str], b: set[str] | frozenset[str]) -> float:
    """Return |a ∩ b| / |a ∪ b|: shared items as a share of all distinct items.

    0.0 when both sets are empty. The union size is computed as |a| + |b| - |a ∩ b| so we
    never build the (possibly large) union set.
    """
    shared = len(a & b)
    union_size = len(a) + len(b) - shared
    return shared / union_size if union_size else 0.0


def containment(part: set[str] | frozenset[str], whole: set[str] | frozenset[str]) -> float:
    """Return |part ∩ whole| / |part|: the share of part's items that also appear in whole.

    Better than Jaccard when one text (the section) is much shorter than the other (the
    topic text): it asks "how much of the section is found in the topic text", ignoring
    how long the topic text is. 0.0 when part is empty (callers treat that case as
    "not measurable" and skip it).
    """
    return len(part & whole) / len(part) if part else 0.0


def mean_or_none(values: Sequence[float]) -> float | None:
    """Return the average of values, or None when there are none to average."""
    return sum(values) / len(values) if values else None


@dataclass(frozen=True)
class TextFeatures:
    """The two word sets we compare for one text: its 5-grams and its content words."""

    ngrams: frozenset[str]
    words: frozenset[str]


def text_features(text: str) -> TextFeatures:
    """Compute the 5-gram set and content-word set of a text once, for reuse."""
    return TextFeatures(
        ngrams=frozenset(text_ngrams(text)),
        words=frozenset(content_words(tokenize(text))),
    )


@dataclass(frozen=True)
class SectionOverlap:
    """Overlap of one section with its linked topics vs. the other topics (one variant).

    5-gram values are None when the section has fewer than 5 words; content-word values
    are None when the section has no content words.
    """

    containment_linked: float | None
    containment_nonlinked: float | None
    jaccard_linked: float | None
    jaccard_nonlinked: float | None
    words_linked: float | None
    words_nonlinked: float | None


def section_overlap(
    section: TextFeatures, linked_ids: frozenset[str], topics: dict[str, TextFeatures]
) -> SectionOverlap:
    """Compare one section with every topic text: mean over linked vs. mean over the rest.

    For each topic we compute 5-gram containment, 5-gram Jaccard and content-word
    containment, then average them separately over the section's linked topics and over
    all other topics. A big linked-minus-other difference in 5-grams means copied wording.
    """
    linked: dict[str, list[float]] = {"c": [], "j": [], "w": []}
    other: dict[str, list[float]] = {"c": [], "j": [], "w": []}
    for cre_id, topic in topics.items():
        bucket = linked if cre_id in linked_ids else other
        if section.ngrams:
            bucket["c"].append(containment(section.ngrams, topic.ngrams))
            bucket["j"].append(jaccard(section.ngrams, topic.ngrams))
        if section.words:
            bucket["w"].append(containment(section.words, topic.words))
    return SectionOverlap(
        containment_linked=mean_or_none(linked["c"]),
        containment_nonlinked=mean_or_none(other["c"]),
        jaccard_linked=mean_or_none(linked["j"]),
        jaccard_nonlinked=mean_or_none(other["j"]),
        words_linked=mean_or_none(linked["w"]),
        words_nonlinked=mean_or_none(other["w"]),
    )


def gap_or_none(linked: float | None, nonlinked: float | None) -> float | None:
    """Return linked - nonlinked, or None if either side is missing."""
    if linked is None or nonlinked is None:
        return None
    return linked - nonlinked


@dataclass(frozen=True)
class OverlapSummary:
    """Word-overlap averages for one standard and one topic-text variant."""

    containment_linked: float | None
    containment_nonlinked: float | None
    containment_gap: float | None
    jaccard_linked: float | None
    jaccard_nonlinked: float | None
    words_linked: float | None
    words_nonlinked: float | None
    words_gap: float | None


def summarize_overlaps(rows: Sequence[SectionOverlap]) -> OverlapSummary:
    """Average per-section overlaps over a standard, skipping sections that are not measurable.

    A section without 5-grams contributes to the content-word averages only.
    """

    def avg(values: Iterable[float | None]) -> float | None:
        return mean_or_none([v for v in values if v is not None])

    c_linked = avg(r.containment_linked for r in rows)
    c_other = avg(r.containment_nonlinked for r in rows)
    w_linked = avg(r.words_linked for r in rows)
    w_other = avg(r.words_nonlinked for r in rows)
    return OverlapSummary(
        containment_linked=c_linked,
        containment_nonlinked=c_other,
        containment_gap=gap_or_none(c_linked, c_other),
        jaccard_linked=avg(r.jaccard_linked for r in rows),
        jaccard_nonlinked=avg(r.jaccard_nonlinked for r in rows),
        words_linked=w_linked,
        words_nonlinked=w_other,
        words_gap=gap_or_none(w_linked, w_other),
    )


# ---------------------------------------------------------------------------
# Embedding cosine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CosineSummary:
    """Mean cosine of sections with their linked topics, with the other topics, and the gap."""

    linked: float
    nonlinked: float
    gap: float


def linked_mask(gold: Sequence[frozenset[str]], topic_ids: Sequence[str]) -> np.ndarray:
    """Return a True/False matrix: row i, column j is True if section i links to topic j."""
    mask = np.zeros((len(gold), len(topic_ids)), dtype=bool)
    for i, ids in enumerate(gold):
        for j, cre_id in enumerate(topic_ids):
            mask[i, j] = cre_id in ids
    return mask


def cosine_summary(
    section_vecs: np.ndarray, topic_vecs: np.ndarray, mask: np.ndarray
) -> CosineSummary:
    """Average cosine with linked topics vs. with the other topics, over all sections.

    Vectors are unit length, so the matrix of dot products section_vecs @ topic_vecs.T is
    the matrix of cosines. For each section (row) we average the linked cells and the
    other cells separately, then average those per-section means over sections, so every
    section counts once whatever its number of links.
    """
    sims = section_vecs @ topic_vecs.T
    n_linked = np.maximum(mask.sum(axis=1), 1)
    n_other = np.maximum((~mask).sum(axis=1), 1)
    linked_means = (sims * mask).sum(axis=1) / n_linked
    other_means = (sims * ~mask).sum(axis=1) / n_other
    linked = float(linked_means.mean())
    nonlinked = float(other_means.mean())
    return CosineSummary(linked=linked, nonlinked=nonlinked, gap=linked - nonlinked)


def cache_file(cache_dir: Path, model_name: str, text: str) -> Path:
    """Return where one text's vector is cached: <cache_dir>/<model>/<sha256 of text>.npy.

    The key is the model name plus a hash of the exact text, so a changed text or a
    different model never reuses a stale vector.
    """
    model_dir = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)
    digest = hashlib.sha256(f"{model_name}\n{text}".encode()).hexdigest()
    return cache_dir / model_dir / f"{digest}.npy"


@dataclass(frozen=True)
class EmbedResult:
    """Vectors for a list of texts, plus how many were computed now vs. read from cache."""

    vectors: np.ndarray
    n_embedded: int
    n_cached: int
    seconds: float


def embed_with_cache(
    texts: Sequence[str],
    embedder: Embedder,
    model_name: str,
    cache_dir: Path,
    batch_size: int,
) -> EmbedResult:
    """Return one unit vector per text, embedding only texts not already in the cache.

    Steps: find the distinct texts with no cached vector, sort them by length (so each
    batch holds texts of similar length and wastes less padding), embed them batch_size
    at a time, and save each vector right after its batch so an interrupted run loses at
    most one batch. Then read every text's vector from the cache, in input order.
    """
    start = time.perf_counter()
    unique = sorted(set(texts))
    missing = [t for t in unique if not cache_file(cache_dir, model_name, t).exists()]
    missing.sort(key=len)
    for i in range(0, len(missing), batch_size):
        batch = missing[i : i + batch_size]
        vectors = embedder.embed(batch)
        for text, vector in zip(batch, vectors, strict=True):
            path = cache_file(cache_dir, model_name, text)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, np.asarray(vector, dtype=np.float32))
    loaded = {t: np.load(cache_file(cache_dir, model_name, t)) for t in unique}
    matrix = np.stack([loaded[t] for t in texts]) if texts else np.zeros((0, embedder.dim))
    return EmbedResult(
        vectors=matrix.astype(np.float32),
        n_embedded=len(missing),
        n_cached=len(unique) - len(missing),
        seconds=time.perf_counter() - start,
    )


# ---------------------------------------------------------------------------
# Per-standard analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    """One test case: a section of the held-out standard and its expert-linked topics."""

    case_id: str
    text: str
    gold: frozenset[str]


def standard_cases(sections: Iterable[Section], standard: str, topic_ids: set[str]) -> list[Case]:
    """Return the test cases of one standard, as defined in docs/CONTRACTS.md section 3.

    A case is a section with non-empty text and at least one expert ('Linked To') link.
    Links to CRE ids that are not in topics.jsonl are dropped, because there is no topic
    text to compare with. Sorted by case_id.
    """
    cases = []
    for s in sections:
        gold = frozenset(c for c in s.expert_cre_ids() if c in topic_ids)
        if s.standard_name == standard and s.section_text.strip() and gold:
            cases.append(Case(f"{s.standard_name}:{s.section_id}", s.section_text, gold))
    return sorted(cases, key=lambda c: c.case_id)


def standards_to_analyse(
    sections: Sequence[Section], topic_ids: set[str], min_sections: int
) -> list[str]:
    """Return, sorted by name, every standard with at least min_sections test cases."""
    names = sorted({s.standard_name for s in sections})
    return [n for n in names if len(standard_cases(sections, n, topic_ids)) >= min_sections]


def variant_topic_texts(
    topics: Sequence[Topic], grouped: dict[str, list[Section]], standard: str
) -> dict[str, dict[str, str]]:
    """Build the three topic-text variants for held-out standard `standard`.

    All three go through build_topic_text, the only place topic text is built:
    - excluded: exclude_standard=standard (what the index really holds);
    - no_exclusion: exclude_standard="" (no standard has that name, so nothing is removed);
    - name_only: no linked sections at all, so just the topic name.
    """
    return {
        VARIANT_EXCLUDED: {
            t.cre_id: build_topic_text(t, grouped.get(t.cre_id, []), standard) for t in topics
        },
        VARIANT_NO_EXCLUSION: {
            t.cre_id: build_topic_text(t, grouped.get(t.cre_id, []), "") for t in topics
        },
        VARIANT_NAME_ONLY: {t.cre_id: build_topic_text(t, [], standard) for t in topics},
    }


def count_exact_copies(cases: Sequence[Case], topic_texts: dict[str, str]) -> int:
    """Count cases whose whole text appears as a line of one of their linked topics' text.

    In the excluded variant that can only happen if ANOTHER standard contains the exact
    same sentence: the clearest form of leakage.
    """
    count = 0
    for case in cases:
        text = case.text.strip()
        if any(text in topic_texts[c].split("\n") for c in case.gold):
            count += 1
    return count


@dataclass(frozen=True)
class StandardResult:
    """Every leakage number for one held-out standard."""

    standard: str
    n_cases: int
    n_short_cases: int  # fewer than 5 words, so no 5-grams to measure
    n_measured_cases: int  # n_cases - n_short_cases
    n_topics_changed_by_exclusion: int  # topics whose text holds some of this standard
    n_exact_copies: int  # cases whose whole text sits verbatim in a linked excluded topic
    leakage_score: float | None
    overlap: dict[str, OverlapSummary]
    cosine: dict[str, CosineSummary]
    top_cases: list[tuple[str, float]] = field(default_factory=list)


def leakage_score(excluded: OverlapSummary) -> float | None:
    """The one leakage score we rank by: excess 5-gram containment in the excluded variant.

    = mean (over cases with 5+ words) of the share of a section's 5-word phrases found in
    its linked topics' index text, minus the same share for unrelated topics. Read it as
    "the fraction of the section's wording that the index holds verbatim for the right
    answer, beyond chance". It uses the excluded variant because that is what the search
    really sees, and 5-grams because sharing five words in a row is rarely coincidence.
    """
    return excluded.containment_gap


def name_echo(result: StandardResult) -> float | None:
    """How much the CRE NAMES alone echo a standard's wording, beyond chance.

    = name-only content-word containment with linked topics minus with other topics: the
    share of a section's distinct content words that appear in the NAME of its correct
    topic, minus the same share for wrong topics. The 5-gram leakage score cannot see
    this route, because CRE names are almost always shorter than five words. Since OpenCRE
    topics have no description, names are the main way a standard's wording can shape the
    index even after exclusion, so this is reported next to the leakage score.
    """
    return result.overlap[VARIANT_NAME_ONLY].words_gap


def rank_by_name_echo(results: Sequence[StandardResult]) -> list[tuple[str, float | None]]:
    """Return (standard, name echo) sorted from most to least echo; missing values last."""
    pairs = [(r.standard, name_echo(r)) for r in results]
    scored = sorted((p for p in pairs if p[1] is not None), key=lambda p: (-(p[1] or 0.0), p[0]))
    return scored + sorted((p for p in pairs if p[1] is None), key=lambda p: p[0])


def top_leaking_cases(
    cases: Sequence[Case], rows: Sequence[SectionOverlap], limit: int = 5
) -> list[tuple[str, float]]:
    """Return up to `limit` cases with the highest linked 5-gram containment (above 0).

    Lets a human open the worst examples and check the copying is real.
    """
    scored = [
        (case.case_id, row.containment_linked)
        for case, row in zip(cases, rows, strict=True)
        if row.containment_linked
    ]
    scored.sort(key=lambda x: (-x[1], x[0]))
    return [(case_id, round(value, 4)) for case_id, value in scored[:limit]]


@dataclass
class EmbedTotals:
    """Running totals of embedding work across standards (for the timing report)."""

    n_embedded: int = 0
    n_cached: int = 0
    seconds: float = 0.0

    def add(self, result: EmbedResult) -> None:
        """Add one embed_with_cache call to the totals."""
        self.n_embedded += result.n_embedded
        self.n_cached += result.n_cached
        self.seconds += result.seconds


def analyse_standard(
    standard: str,
    topics: Sequence[Topic],
    sections: Sequence[Section],
    grouped: dict[str, list[Section]],
    embedder: Embedder,
    model_name: str,
    cache_dir: Path,
    batch_size: int,
    totals: EmbedTotals,
) -> StandardResult:
    """Compute word overlap and embedding cosine for one held-out standard.

    1. Build its test cases and the three topic-text variants.
    2. Word overlap of every case with every topic, per variant, then average.
    3. Embed the case texts and every variant's topic texts (cached), and compare.
    """
    topic_ids = [t.cre_id for t in topics]
    cases = standard_cases(sections, standard, set(topic_ids))
    texts = variant_topic_texts(topics, grouped, standard)
    case_features = [text_features(c.text) for c in cases]

    overlap: dict[str, OverlapSummary] = {}
    excluded_rows: list[SectionOverlap] = []
    for variant in VARIANTS:
        topic_features = {cid: text_features(t) for cid, t in texts[variant].items()}
        rows = [
            section_overlap(f, c.gold, topic_features)
            for c, f in zip(cases, case_features, strict=True)
        ]
        overlap[variant] = summarize_overlaps(rows)
        if variant == VARIANT_EXCLUDED:
            excluded_rows = rows

    section_result = embed_with_cache(
        [c.text for c in cases], embedder, model_name, cache_dir, batch_size
    )
    totals.add(section_result)
    mask = linked_mask([c.gold for c in cases], topic_ids)
    cosine: dict[str, CosineSummary] = {}
    for variant in VARIANTS:
        topic_result = embed_with_cache(
            [texts[variant][cid] for cid in topic_ids], embedder, model_name, cache_dir, batch_size
        )
        totals.add(topic_result)
        cosine[variant] = cosine_summary(section_result.vectors, topic_result.vectors, mask)

    n_short = sum(1 for f in case_features if not f.ngrams)
    changed = sum(
        1 for cid in topic_ids if texts[VARIANT_EXCLUDED][cid] != texts[VARIANT_NO_EXCLUSION][cid]
    )
    return StandardResult(
        standard=standard,
        n_cases=len(cases),
        n_short_cases=n_short,
        n_measured_cases=len(cases) - n_short,
        n_topics_changed_by_exclusion=changed,
        n_exact_copies=count_exact_copies(cases, texts[VARIANT_EXCLUDED]),
        leakage_score=leakage_score(overlap[VARIANT_EXCLUDED]),
        overlap=overlap,
        cosine=cosine,
        top_cases=top_leaking_cases(cases, excluded_rows),
    )


@dataclass(frozen=True)
class AnalysisResult:
    """All per-standard results plus the cost of the run (time, memory, embedding work)."""

    model_name: str
    n_topics: int
    n_sections: int
    min_sections: int
    standards: list[StandardResult]
    wall_seconds: float
    embed_seconds: float
    n_texts_embedded: int
    n_texts_cached: int
    peak_rss_mb: float
    mps_allocated_mb: float | None


def run_analysis(
    topics: Sequence[Topic],
    sections: Sequence[Section],
    embedder: Embedder,
    model_name: str,
    cache_dir: Path,
    batch_size: int,
    min_sections: int,
) -> AnalysisResult:
    """Run the leakage analysis for every standard with at least min_sections test cases.

    The caller creates the embedder once (one model loaded for the whole run); we record
    wall time, embedding time and peak memory so the cost on an 8 GB laptop is visible.
    """
    start = time.perf_counter()
    grouped = sections_by_topic(sections)
    topic_ids = {t.cre_id for t in topics}
    totals = EmbedTotals()
    results = [
        analyse_standard(
            name, topics, sections, grouped, embedder, model_name, cache_dir, batch_size, totals
        )
        for name in standards_to_analyse(sections, topic_ids, min_sections)
    ]
    return AnalysisResult(
        model_name=model_name,
        n_topics=len(topics),
        n_sections=len(sections),
        min_sections=min_sections,
        standards=results,
        wall_seconds=time.perf_counter() - start,
        embed_seconds=totals.seconds,
        n_texts_embedded=totals.n_embedded,
        n_texts_cached=totals.n_cached,
        peak_rss_mb=peak_rss_mb(),
        mps_allocated_mb=mps_allocated_mb(),
    )


# ---------------------------------------------------------------------------
# Ranking and recommendation (pure, unit-tested)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoreRow:
    """The inputs the recommendation needs for one standard."""

    standard: str
    n_measured_cases: int
    leakage_score: float | None


def score_rows(results: Sequence[StandardResult]) -> list[ScoreRow]:
    """Reduce full results to the few numbers the ranking and recommendation use."""
    return [ScoreRow(r.standard, r.n_measured_cases, r.leakage_score) for r in results]


def rank_by_leakage(rows: Sequence[ScoreRow]) -> list[ScoreRow]:
    """Sort standards from most to least leakage; standards with no score go last.

    Ties are broken by name so the order is always the same.
    """
    scored = sorted(
        (r for r in rows if r.leakage_score is not None),
        key=lambda r: (-(r.leakage_score or 0.0), r.standard),
    )
    unscored = sorted((r for r in rows if r.leakage_score is None), key=lambda r: r.standard)
    return scored + unscored


@dataclass(frozen=True)
class Recommendation:
    """Which standard to test on, and whether ASVS must be reported separately."""

    main_standard: str | None
    main_score: float | None
    easy_case_leaks: bool | None  # None when the easy-case standard was not analysed
    easy_case_standard: str | None  # set only when it leaks
    eligible: list[str]
    notes: list[str]


def recommend(
    rows: Sequence[ScoreRow],
    min_cases: int = MIN_MAIN_CASES,
    leak_threshold: float = LEAK_THRESHOLD,
    easy_case: str = EASY_CASE_STANDARD,
) -> Recommendation:
    """Pick the main test standard and decide whether ASVS is an "easy case".

    Rule, in plain words:
    (b) ASVS leaks if its leakage score is >= leak_threshold. Then its results must be
        reported separately as the easy case, and it cannot be the main test standard.
    (a) Among the remaining standards with at least min_cases measurable cases (cases
        with 5+ words, so the score is based on enough data), the main test standard is
        the one with the LOWEST leakage score. Ties: more measurable cases wins, then name.
    If nothing qualifies, main_standard is None and a note says why.
    """
    easy_row = next((r for r in rows if r.standard == easy_case), None)
    easy_leaks: bool | None = None
    if easy_row is not None and easy_row.leakage_score is not None:
        easy_leaks = easy_row.leakage_score >= leak_threshold

    candidates: list[tuple[float, int, str]] = []
    for r in rows:
        if r.leakage_score is None or r.n_measured_cases < min_cases:
            continue
        if r.standard == easy_case and easy_leaks:
            continue
        candidates.append((r.leakage_score, -r.n_measured_cases, r.standard))
    candidates.sort()

    notes: list[str] = []
    main = candidates[0] if candidates else None
    if main is None:
        notes.append(
            f"No standard has at least {min_cases} measurable cases and a leakage score "
            "(excluding a leaking ASVS), so no main test standard can be recommended."
        )
    elif main[0] >= leak_threshold:
        notes.append(
            f"Warning: even the lowest-leakage eligible standard ({main[2]}) has a score "
            f"of {main[0]:.3f}, at or above the leak threshold {leak_threshold}."
        )
    if easy_leaks:
        notes.append(
            f"{easy_case} leaks (score {easy_row.leakage_score if easy_row else 0:.3f} >= "
            f"{leak_threshold}): report its results separately as the easy case."
        )
    elif easy_leaks is None:
        notes.append(f"{easy_case} was not analysed (or has no measurable cases).")
    return Recommendation(
        main_standard=main[2] if main else None,
        main_score=main[0] if main else None,
        easy_case_leaks=easy_leaks,
        easy_case_standard=easy_case if easy_leaks else None,
        eligible=[c[2] for c in candidates],
        notes=notes,
    )
