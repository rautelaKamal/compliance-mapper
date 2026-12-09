"""The live service's building blocks: retrieve, verify, and look up a topic.

Each make_* function takes its real dependencies (a database connection source, an
embedder, LLM calls) and returns the plain function the workflow needs (RetrieveFn,
VerifyFn, TopicLookup in live_models.py). Tests pass fakes; compliance_mapper/live_wiring.py
passes the real ones.

What is the same as the adopted step 6b (owner, 2026-12-09, after the TEST run;
docs/TEST-RESULTS.md):
- retrieve = step 1b's retriever with step 6b's embedding model (the fine-tuned bge-m3
  of seed 1, compliance_mapper/live_model.py; or the public base model when .env says
  LIVE_EMBEDDING=base, which makes it step 5's configuration, live_wiring.py): dense top
  50 + full-text top 50 on the query's first line, fused with RRF (k = 60), top 10 kept;
- verify = step 5's verifier: the same prompt (v4: step 4's v3 plus the none_fit
  question; letters instead of ids, ids stripped), the same answer check and the same
  final order (verdict, then confidence inside "match", then retriever rank). none_fit
  is passed on to the reviewer, who sees it as a warning.
What is different, on purpose:
- the index is the live variant (topic_text.LIVE_VARIANT), embedded with the same model
  as the queries: every standard's text is in it, because a live query is not a section
  of any standard;
- the verifier may fall back to a second LLM when the first one fails, but only if .env
  says LIVE_GEMINI_FALLBACK=on (off by default, owner 2026-12-03: live sessions use Groq
  only; scored runs never have a fallback);
- nothing is cached: every live query is answered fresh.
"""

import threading
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from typing import Any

from compliance_mapper.db import Connection, vector_literal
from compliance_mapper.embedding import Embedder
from compliance_mapper.fulltext import DEFAULT_NORMALIZATION, rank_by_keywords
from compliance_mapper.hybrid import DEFAULT_DEPTH, first_line, ids_only
from compliance_mapper.live_model import LIVE_MODEL_NAME
from compliance_mapper.live_models import (
    Candidate,
    LinkedSection,
    RetrieveFn,
    TopicDetail,
    TopicLookup,
    VerifierResult,
    VerifyFn,
)
from compliance_mapper.llm_client import LlmCall
from compliance_mapper.records import EXPERT_LINK
from compliance_mapper.restricted import shown_id, shown_text
from compliance_mapper.rrf import DEFAULT_RRF_K, rrf_fuse
from compliance_mapper.search import count_variant_rows, rank_topics
from compliance_mapper.topic_text import LIVE_VARIANT
from compliance_mapper.verifier import (
    PROMPT_VERSION_ABSTAIN,
    K,
    build_prompt,
    check_judgements,
    label_map,
    order_by_verdict,
    with_cre_ids,
)

# Where a function gets a database connection: pool.connection in the live service (one
# connection per request thread), a fixed test connection in tests.
ConnectionSource = Callable[[], AbstractContextManager[Connection]]
# (name shown to users, e.g. "groq/openai/gpt-oss-120b", the call itself)
NamedLlm = tuple[str, LlmCall]

NAMES_SQL = "SELECT cre_id, name FROM topics WHERE cre_id = ANY(%s)"
TEXTS_SQL = """
SELECT cre_id, topic_text FROM topic_embeddings
WHERE variant = %s AND model = %s AND cre_id = ANY(%s)
"""
TOPIC_SQL = "SELECT cre_id, name, parent_cre_ids FROM topics WHERE cre_id = %s"
LINKED_SECTIONS_SQL = """
SELECT s.standard_name, s.section_id, s.section_text, s.hyperlink
FROM section_topic_links AS l
JOIN standard_sections AS s USING (standard_name, section_id)
WHERE l.cre_id = %s AND l.link_type = %s
ORDER BY s.standard_name, s.section_id
"""
ERROR_CHARS = 300  # how much of a malformed answer's reason is kept in verifier_error
# The live prompt: step 5's v4, the verifier of the adopted step 6b. Its answer schema
# (verifier.SCHEMAS[LIVE_PROMPT_VERSION]) is what live_wiring gives the LLM calls.
LIVE_PROMPT_VERSION = PROMPT_VERSION_ABSTAIN


LIVE_INDEX_COMMAND = "uv run python -m scripts.embed_topics --live"


def live_index_command(model_name: str) -> str:
    """The command that builds the live index for this model.

    The fine-tuned seed 1 (live_model.LIVE_MODEL_NAME, the default) needs the model folder
    and name. Plain --live builds the base model's index (LIVE_EMBEDDING=base).
    """
    if model_name == LIVE_MODEL_NAME:
        folder = f"data/models/{LIVE_MODEL_NAME}"
        return f"{LIVE_INDEX_COMMAND} --model-path {folder} --model-name {LIVE_MODEL_NAME}"
    return LIVE_INDEX_COMMAND


def require_live_index(conn: Connection, model_name: str) -> None:
    """Stop if the live index has no rows for this model (never fall back to another one).

    The other variants each leave a standard out, and another model's rows hold other
    vectors; using either silently would give worse answers with no warning. The message
    names the command that builds this model's live index (live_index_command).
    """
    if count_variant_rows(conn, LIVE_VARIANT, model_name) == 0:
        raise RuntimeError(
            f"no live index for model {model_name!r}; "
            f"build it with: {live_index_command(model_name)}"
        )


def live_ranking(
    conn: Connection, query_vector: str, query: str, model_name: str, k: int = K
) -> list[str]:
    """Step 1b over the live index: the top k topic ids for one query, best first.

    Dense (cosine) top DEFAULT_DEPTH and full-text top DEFAULT_DEPTH on the query's first
    line, fused with RRF (k = DEFAULT_RRF_K): the settings of the adopted retriever.
    query_vector is the query's embedding as a pgvector literal.
    """
    dense = ids_only(rank_topics(conn, query_vector, LIVE_VARIANT, model_name, DEFAULT_DEPTH))
    keywords = ids_only(
        rank_by_keywords(
            conn, first_line(query), LIVE_VARIANT, model_name, DEFAULT_DEPTH, DEFAULT_NORMALIZATION
        )
    )
    return [cre_id for cre_id, _score in rrf_fuse([dense, keywords], top_n=k, k=DEFAULT_RRF_K)]


def topic_names(conn: Connection, cre_ids: Sequence[str]) -> dict[str, str]:
    """cre_id -> topic name for the given ids."""
    rows = conn.execute(NAMES_SQL, (list(cre_ids),)).fetchall()
    return {str(cre_id): str(name) for cre_id, name in rows}


def read_live_texts(conn: Connection, cre_ids: Sequence[str], model_name: str) -> dict[str, str]:
    """cre_id -> the topic's text in the live index (the text the verifier is shown)."""
    rows = conn.execute(TEXTS_SQL, (LIVE_VARIANT, model_name, list(cre_ids))).fetchall()
    return {str(cre_id): str(text) for cre_id, text in rows}


def make_retrieve(connection: ConnectionSource, embedder: Embedder, model_name: str) -> RetrieveFn:
    """A RetrieveFn: query -> the top 10 candidates of the live index, in retriever order.

    One lock around the embedder: the API answers requests on several threads, and one
    model instance should embed one query at a time.
    """
    lock = threading.Lock()

    def retrieve(query: str) -> list[Candidate]:
        """The retriever's top 10 for query, with names, no verdicts yet."""
        with lock:
            vector = vector_literal(embedder.embed([query])[0])
        with connection() as conn:
            require_live_index(conn, model_name)
            ids = live_ranking(conn, vector, query, model_name)
            names = topic_names(conn, ids)
        return [
            Candidate(cre_id=cre_id, name=names[cre_id], retriever_rank=rank)
            for rank, cre_id in enumerate(ids, start=1)
        ]

    return retrieve


def error_summary(error: BaseException) -> str:
    """The error's type and HTTP status code, never its message.

    A provider's message can name the account (a Groq 429 names the organization id, a
    Google error the project) or echo request details, and verifier_error is stored,
    returned to API and MCP clients, and traced. So only the type and the status code
    (from .status_code or .code, along the __cause__ chain) are kept (cold review,
    2026-12-03).
    """
    current: BaseException | None = error
    while current is not None:
        for name in ("status_code", "code"):
            value = getattr(current, name, None)
            if isinstance(value, int) and 100 <= value <= 599:
                return f"{type(error).__name__} (HTTP {value})"
        current = current.__cause__
    return type(error).__name__


def judge_with(call: LlmCall, prompt: str, labels: Sequence[str]) -> tuple[Any, str | None]:
    """One LLM's parsed answer (judgements by letter, and none_fit), or None and the reason
    its answer is unusable.

    An API error (rate limit, outage, timeout) is caught here on purpose: in the live
    service the next LLM is tried instead. For an API error only error_summary is kept;
    for a malformed answer, our own check's reason, cut to ERROR_CHARS. An answer without
    a true/false none_fit counts as malformed too (none_fit_problem).
    """
    try:
        record = call(prompt)
    except Exception as error:  # any provider failure: try the next LLM
        return None, error_summary(error)
    parsed = record["parsed"]
    failure = (
        record["parsing_error"] or check_judgements(parsed, labels) or none_fit_problem(parsed)
    )
    if failure:
        return None, str(failure)[:ERROR_CHARS]
    return parsed, None


def none_fit_problem(parsed: dict[str, Any]) -> str | None:
    """Why the answer's none_fit is unusable, or None if it is true or false.

    Prompt v4's schema makes none_fit a required boolean, so a parsed answer should always
    have it. This check makes sure an answer without it (say, in an older shape) is
    treated as malformed, so the next LLM is tried, instead of failing the whole mapping.
    """
    if not isinstance(parsed.get("none_fit"), bool):
        return "none_fit is missing or not true/false"
    return None


def ordered_candidates(
    candidates: Sequence[Candidate], judgements: Sequence[dict[str, Any]]
) -> list[Candidate]:
    """The candidates in step 4's final order (step 5 keeps it), each with its verdict and
    confidence."""
    by_id = {c.cre_id: c for c in candidates}
    judged = {j["cre_id"]: j for j in judgements}
    order = order_by_verdict([c.cre_id for c in candidates], judgements)
    return [
        by_id[cre_id].model_copy(
            update={
                "verdict": judged[cre_id]["verdict"],
                "confidence": judged[cre_id]["confidence"],
            }
        )
        for cre_id in order
    ]


def make_verify(texts: Callable[[list[str]], dict[str, str]], llms: Sequence[NamedLlm]) -> VerifyFn:
    """A VerifyFn: judge the candidates with the first LLM that gives a usable answer.

    texts gives the topics' live-index texts. llms are tried in order (Groq, then the
    Gemini fallback only if .env switched it on); each must answer in prompt v4's schema.
    If none answers usably, the candidates keep the retriever's order without verdicts,
    verifier_error lists every LLM's reason and none_fit is None.
    """

    def verify(query: str, candidates: list[Candidate]) -> VerifierResult:
        """Build prompt v4 for these candidates, ask the LLMs, return the result."""
        ids = [c.cre_id for c in candidates]
        found = texts(ids)
        prompt = build_prompt(query, [found[cre_id] for cre_id in ids], LIVE_PROMPT_VERSION)
        labels = label_map(ids)
        reasons = []
        for name, call in llms:
            parsed, reason = judge_with(call, prompt, list(labels))
            if parsed is not None:
                judged = with_cre_ids(parsed["judgements"], labels)
                return VerifierResult(
                    candidates=ordered_candidates(candidates, judged),
                    verifier=name,
                    verifier_error=None,
                    none_fit=parsed["none_fit"],
                )
            reasons.append(f"{name}: {reason}")
        return VerifierResult(
            candidates=list(candidates), verifier=None, verifier_error="; ".join(reasons)
        )

    return verify


def make_texts(
    connection: ConnectionSource, model_name: str
) -> Callable[[list[str]], dict[str, str]]:
    """The live-index texts lookup make_verify needs, reading from the database."""

    def texts(cre_ids: list[str]) -> dict[str, str]:
        """cre_id -> live-index text, for these ids."""
        with connection() as conn:
            return read_live_texts(conn, cre_ids, model_name)

    return texts


def fetch_topic(conn: Connection, cre_id: str) -> TopicDetail | None:
    """One topic with the sections experts linked to it ("Linked To" only), or None.

    Each section's text passes through restricted.shown_text: full text only for the
    allow-listed standards, the title for ISO 27001, Cloud Controls Matrix and ETSI, and
    the "[text omitted: licence]" marker for any other standard (owner, 2026-12-03).
    restricted.shown_id cuts a hidden text out of an id that repeats it.
    """
    row = conn.execute(TOPIC_SQL, (cre_id,)).fetchone()
    if row is None:
        return None
    sections = conn.execute(LINKED_SECTIONS_SQL, (cre_id, EXPERT_LINK)).fetchall()
    return TopicDetail(
        cre_id=str(row[0]),
        name=str(row[1]),
        parent_cre_ids=[str(p) for p in row[2]],
        linked_sections=[
            LinkedSection(
                standard_name=s[0],
                section_id=shown_id(s[0], s[1], s[2]),
                section_text=shown_text(s[0], s[2]),
                hyperlink=s[3],
            )
            for s in sections
        ],
    )


def make_topic_lookup(connection: ConnectionSource) -> TopicLookup:
    """A TopicLookup: cre_id -> TopicDetail, or None if there is no such topic."""

    def lookup(cre_id: str) -> TopicDetail | None:
        """Read one topic and its expert-linked sections."""
        with connection() as conn:
            return fetch_topic(conn, cre_id)

    return lookup


def make_topic_exists(connection: ConnectionSource) -> Callable[[str], bool]:
    """cre_id -> True if the topic exists (the workflow checks "correct" decisions with it)."""

    def exists(cre_id: str) -> bool:
        """True if there is a topic with this id."""
        with connection() as conn:
            return conn.execute(TOPIC_SQL, (cre_id,)).fetchone() is not None

    return exists
