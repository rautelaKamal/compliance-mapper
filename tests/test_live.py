"""The live service's building blocks (compliance_mapper/live.py) and the live index."""

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

import pytest

from compliance_mapper.db import Connection
from compliance_mapper.embed_topics import embed_live_variant, embed_variant, live_topic_texts
from compliance_mapper.embedding import FakeEmbedder
from compliance_mapper.live import (
    ERROR_CHARS,
    LIVE_PROMPT_VERSION,
    error_summary,
    fetch_topic,
    judge_with,
    make_retrieve,
    make_texts,
    make_topic_exists,
    make_topic_lookup,
    make_verify,
    none_fit_problem,
    ordered_candidates,
)
from compliance_mapper.live_models import Candidate
from compliance_mapper.records import EXPERT_LINK, Section, Topic
from compliance_mapper.restricted import OMITTED
from compliance_mapper.topic_text import LIVE_VARIANT
from compliance_mapper.verifier import (
    NONE_FIT_RULE,
    PROMPT_VERSION_ABSTAIN,
    build_prompt,
    order_by_verdict,
)

FAKE = "fake"


def candidates(n: int) -> list[Candidate]:
    """n candidates t1..tn in retriever order."""
    return [Candidate(cre_id=f"t{i}", name=f"topic {i}", retriever_rank=i) for i in range(1, n + 1)]


def answer(verdicts: list[tuple[str, float]], none_fit: bool = False) -> dict[str, Any]:
    """A well-formed prompt-v4 LLM record judging letters A, B, ... with these verdicts."""
    judgements = [
        {"label": "ABCDEFGHIJ"[i], "verdict": v, "confidence": c}
        for i, (v, c) in enumerate(verdicts)
    ]
    return {"parsed": {"judgements": judgements, "none_fit": none_fit}, "parsing_error": None}


def texts_for(ids: list[str]) -> dict[str, str]:
    """Fake live-index texts: the topic id as its text."""
    return {cre_id: f"text of {cre_id}" for cre_id in ids}


class ProviderError(Exception):
    """Like an SDK error: an HTTP status code and a message naming the account."""

    status_code = 503


def failing(prompt: str) -> dict[str, Any]:
    """An LLM call that fails like a provider outage, with a private value in its message."""
    raise ProviderError("UNAVAILABLE for organization org_SECRET123 " + "x" * 1000)


GOOD = answer([("no_match", 0.9), ("related", 0.6), ("match", 0.8)])


def test_verify_uses_the_first_llm_and_step_4_order() -> None:
    verify = make_verify(texts_for, [("groq/m", lambda p: GOOD), ("gemini/m", failing)])
    result = verify("q", candidates(3))
    assert result.verifier == "groq/m"
    assert result.verifier_error is None
    assert result.none_fit is False
    assert [c.cre_id for c in result.candidates] == ["t3", "t2", "t1"]
    assert [(c.verdict, c.confidence) for c in result.candidates] == [
        ("match", 0.8),
        ("related", 0.6),
        ("no_match", 0.9),
    ]
    assert [c.retriever_rank for c in result.candidates] == [3, 2, 1]


def test_verify_falls_back_when_the_first_llm_fails() -> None:
    result = make_verify(texts_for, [("groq/m", failing), ("gemini/m", lambda p: GOOD)])(
        "q", candidates(3)
    )
    assert result.verifier == "gemini/m"


def test_verify_falls_back_on_a_malformed_answer() -> None:
    missing_c = answer([("match", 0.9), ("related", 0.5)])
    result = make_verify(
        texts_for, [("groq/m", lambda p: missing_c), ("gemini/m", lambda p: GOOD)]
    )("q", candidates(3))
    assert result.verifier == "gemini/m"


def test_verify_keeps_retriever_order_when_every_llm_fails() -> None:
    malformed = {"parsed": None, "parsing_error": "bad json"}
    result = make_verify(texts_for, [("groq/m", failing), ("gemini/m", lambda p: malformed)])(
        "q", candidates(3)
    )
    assert result.verifier is None
    assert result.none_fit is None
    assert [c.cre_id for c in result.candidates] == ["t1", "t2", "t3"]
    assert all(c.verdict is None for c in result.candidates)
    assert result.verifier_error is not None
    assert result.verifier_error == "groq/m: ProviderError (HTTP 503); gemini/m: bad json"
    assert "org_SECRET123" not in result.verifier_error


def test_verify_prompt_shows_texts_and_letters_never_ids() -> None:
    seen: list[str] = []

    def record(prompt: str) -> dict[str, Any]:
        """Keep the prompt, answer well."""
        seen.append(prompt)
        return GOOD

    make_verify(lambda ids: {i: f"words about {i[-1]}" for i in ids}, [("x", record)])(
        "Admins need an OTP", candidates(3)
    )
    assert "Admins need an OTP" in seen[0]
    assert "Candidate C:" in seen[0] and "words about 3" in seen[0]
    assert "t1" not in seen[0]


def test_verify_asks_prompt_v4_and_passes_none_fit_on() -> None:
    """The live verifier is step 5's: prompt v4 asks for none_fit, and the answer's value
    reaches the result unchanged, with step 4's order of the candidates."""
    seen: list[str] = []

    def record(prompt: str) -> dict[str, Any]:
        """Keep the prompt, answer that none fits."""
        seen.append(prompt)
        return answer([("related", 0.4), ("no_match", 0.9)], none_fit=True)

    result = make_verify(texts_for, [("groq/m", record)])("q", candidates(2))
    assert LIVE_PROMPT_VERSION == PROMPT_VERSION_ABSTAIN
    assert seen[0] == build_prompt("q", ["text of t1", "text of t2"], PROMPT_VERSION_ABSTAIN)
    assert NONE_FIT_RULE in seen[0]
    assert result.none_fit is True
    assert [c.cre_id for c in result.candidates] == ["t1", "t2"]


def test_verify_falls_back_when_an_answer_has_no_none_fit() -> None:
    """An answer in step 4's shape (no none_fit) is malformed for prompt v4: next LLM."""
    v3_shape = {"parsed": {"judgements": GOOD["parsed"]["judgements"]}, "parsing_error": None}
    result = make_verify(texts_for, [("groq/m", lambda p: v3_shape), ("gemini/m", lambda p: GOOD)])(
        "q", candidates(3)
    )
    assert result.verifier == "gemini/m"
    assert result.none_fit is False


def test_none_fit_problem_accepts_only_true_or_false() -> None:
    judgements = GOOD["parsed"]["judgements"]
    assert none_fit_problem({"judgements": judgements, "none_fit": True}) is None
    assert none_fit_problem({"judgements": judgements, "none_fit": False}) is None
    assert none_fit_problem({"judgements": judgements}) is not None
    assert none_fit_problem({"judgements": judgements, "none_fit": "yes"}) is not None


def test_judge_with_keeps_only_type_and_status_of_an_api_error() -> None:
    judgements, reason = judge_with(failing, "p", ["A"])
    assert (judgements, reason) == (None, "ProviderError (HTTP 503)")


def test_error_summary_reads_the_cause_chain_and_never_the_message() -> None:
    try:
        try:
            raise ProviderError("org_SECRET123")
        except ProviderError as inner:
            raise RuntimeError("wrapped org_SECRET123") from inner
    except RuntimeError as outer:
        assert error_summary(outer) == "RuntimeError (HTTP 503)"
    assert error_summary(ValueError("org_SECRET123")) == "ValueError"


def test_judge_with_cuts_a_long_malformed_reason() -> None:
    def malformed(prompt: str) -> dict[str, Any]:
        """A parse failure with a very long reason."""
        return {"parsed": None, "parsing_error": "y" * 1000}

    judgements, reason = judge_with(malformed, "p", ["A"])
    assert judgements is None and reason == "y" * ERROR_CHARS


def test_ordered_candidates_matches_order_by_verdict() -> None:
    judged = [
        {"cre_id": "t1", "verdict": "related", "confidence": 0.9},
        {"cre_id": "t2", "verdict": "match", "confidence": 0.7},
        {"cre_id": "t3", "verdict": "match", "confidence": 0.95},
    ]
    got = [c.cre_id for c in ordered_candidates(candidates(3), judged)]
    assert got == order_by_verdict(["t1", "t2", "t3"], judged) == ["t3", "t2", "t1"]


def test_live_variant_can_never_be_an_eval_variant() -> None:
    """Eval code only reads variant_name(X) = "exclude:<X>"; the live label never matches."""
    assert not LIVE_VARIANT.startswith("exclude:")


def test_live_topic_texts_include_every_standard(
    tiny_topics: list[Topic], tiny_sections: list[Section]
) -> None:
    texts = dict(live_topic_texts(tiny_topics, tiny_sections))
    assert "regulated private data is stored encrypted" in texts["200-002"]  # ASVS
    assert "SC-28 PROTECTION OF INFORMATION AT REST" in texts["200-002"]  # NIST
    assert "Missing Encrypt" in texts["200-002"]  # CWE (expert link)


# ---- database ---------------------------------------------------------------------------


def fixed(conn: Connection) -> "Any":
    """A ConnectionSource that always hands out the same test connection."""

    @contextmanager
    def source() -> Iterator[Connection]:
        """Yield the test connection (never closed here)."""
        yield conn

    def make() -> AbstractContextManager[Connection]:
        """One context manager per use, like pool.connection()."""
        return source()

    return make


@pytest.mark.db
def test_embed_live_variant_stores_every_topic_with_all_standards(loaded_db: Connection) -> None:
    report = embed_live_variant(loaded_db, FakeEmbedder(), FAKE, batch_size=2)
    assert (report["variant"], report["n_texts"], report["exclude_standard"]) == (
        LIVE_VARIANT,
        5,
        None,
    )
    texts = make_texts(fixed(loaded_db), FAKE)(["200-002"])
    assert "SC-28" in texts["200-002"] and "regulated private data" in texts["200-002"]


@pytest.mark.db
def test_retrieve_reads_the_live_index_and_fails_loudly_without_it(loaded_db: Connection) -> None:
    retrieve = make_retrieve(fixed(loaded_db), FakeEmbedder(), FAKE)
    embed_variant(loaded_db, FakeEmbedder(), FAKE, "ASVS", batch_size=2)  # an eval variant only
    with pytest.raises(RuntimeError, match="no live index"):
        retrieve("one-time password for administrative logins")
    embed_live_variant(loaded_db, FakeEmbedder(), FAKE, batch_size=2)
    got = retrieve("one-time password for administrative logins")
    assert len(got) == 5  # the tiny fixture has 5 topics
    assert [c.retriever_rank for c in got] == [1, 2, 3, 4, 5]
    assert got[0].cre_id == "100-002"  # only the live index has the ASVS OTP text
    assert got[0].name == "Multi-factor authentication"


@pytest.mark.db
def test_topic_lookup_lists_expert_linked_sections_only(loaded_db: Connection) -> None:
    topic = fetch_topic(loaded_db, "200-002")
    assert topic is not None
    assert topic.parent_cre_ids == ["200-001"]
    assert [(s.standard_name, s.section_id) for s in topic.linked_sections] == [
        ("ASVS", "V6.1.1"),
        ("ASVS", "V7.1.1"),
        ("CWE", "311"),
        ("NIST 800-53 v5", "SC-28 PROTECTION OF INFORMATION AT REST"),
    ]
    assert make_topic_lookup(fixed(loaded_db))("999-999") is None
    multi = make_topic_lookup(fixed(loaded_db))("100-002")
    assert multi is not None
    assert "CWE" not in {s.standard_name for s in multi.linked_sections}  # machine link only


@pytest.mark.db
def test_topic_lookup_hides_full_text_outside_the_allow_list(loaded_db: Connection) -> None:
    """ISO 27001 shows its title, PCI DSS only its id, ASVS its full text (made-up texts).

    Owner decision 2026-12-03 (compliance_mapper/restricted.py, shown_text).
    """
    pci_text = "A made-up requirement standing in for a full PCI DSS text."
    long_iso_text = "Made-up ISO text longer than a title. " * 4
    made_up = [
        ("ISO 27001", "9.9", "Made-up control title"),
        ("PCI DSS", "9.9.9", pci_text),
        ("PCI DSS", f"9.9.8 {pci_text}", pci_text),  # a collided id repeats the text
        ("ISO 27001", f"9.8 {long_iso_text}", long_iso_text),
    ]
    for standard, section_id, text in made_up:
        loaded_db.execute(
            "INSERT INTO standard_sections (standard_name, section_id, section_text, hyperlink)"
            " VALUES (%s, %s, %s, NULL)",
            (standard, section_id, text),
        )
        loaded_db.execute(
            "INSERT INTO section_topic_links (standard_name, section_id, cre_id, link_type)"
            " VALUES (%s, %s, %s, %s)",
            (standard, section_id, "200-002", EXPERT_LINK),
        )
    topic = fetch_topic(loaded_db, "200-002")
    assert topic is not None
    shown = {(s.standard_name, s.section_id): s.section_text for s in topic.linked_sections}
    assert shown[("ISO 27001", "9.9")] == "Made-up control title"
    assert shown[("PCI DSS", "9.9.9")] == OMITTED
    assert shown[("PCI DSS", "9.9.8")] == OMITTED  # the text is cut out of the id too
    assert shown[("ISO 27001", "9.8")] == OMITTED  # too long to be a title
    assert shown[("ASVS", "V6.1.1")] not in ("", OMITTED)


@pytest.mark.db
def test_topic_exists(loaded_db: Connection) -> None:
    exists = make_topic_exists(fixed(loaded_db))
    assert exists("100-001") and not exists("999-999")


def test_reviewer_name_cannot_be_blank() -> None:
    """A reviewer of only spaces is refused; spaces around a name are removed."""
    from pydantic import ValidationError

    from compliance_mapper.live_models import ReviewDecision

    with pytest.raises(ValidationError):
        ReviewDecision(action="reject", reviewer="   ")
    assert ReviewDecision(action="reject", reviewer="  ana ").reviewer == "ana"
