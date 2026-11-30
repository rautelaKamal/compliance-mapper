"""Pair building and truncation with the REAL bge-reranker-base tokenizer.

Downloads tokenizer files only (no model weights). Skipped only if `transformers` is not
installed or the tokenizer files cannot be downloaded. CI installs the `tokenizer`
extra so this test runs there.
"""

from typing import Any

import pytest

from compliance_mapper.rerank import (
    MAX_LENGTH,
    QUERY_MAX_TOKENS,
    RERANKER_MODEL,
    RERANKER_REVISION,
    build_pair,
    check_pair_layout,
    cut_pair,
)

LONG_QUERY = " ".join(f"Verify control number {i} for access policy review." for i in range(80))
LONG_TOPIC = " ".join(
    f"Session management requirement {i} for logout handling." for i in range(120)
)


@pytest.fixture(scope="module")
def tokenizer() -> Any:
    """The real tokenizer at the pinned revision, or skip if it cannot be had."""
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            RERANKER_MODEL, revision=RERANKER_REVISION
        )
    except OSError as error:  # no network / not cached
        pytest.skip(f"tokenizer files not available: {error}")


def ids(tokenizer: Any, text: str) -> list[int]:
    """Token ids of a text without special tokens."""
    out: list[int] = tokenizer(text, add_special_tokens=False)["input_ids"]
    return out


def test_build_pair_equals_the_tokenizers_own_pair_encoding(tokenizer: Any) -> None:
    query, topic = "All admin logins need an OTP", "Multi-factor authentication"
    built = build_pair(
        tokenizer.cls_token_id, tokenizer.sep_token_id, ids(tokenizer, query), ids(tokenizer, topic)
    )
    assert built == tokenizer(query, topic)["input_ids"]
    # Layout <s> q </s></s> t </s>: 4 special tokens.
    assert built[0] == tokenizer.cls_token_id and built[-1] == tokenizer.sep_token_id
    assert tokenizer.num_special_tokens_to_add(pair=True) == 4
    check_pair_layout(tokenizer)  # the load-time check passes


def test_long_query_and_topic_cut_to_exactly_512(tokenizer: Any) -> None:
    q_full, t_full = ids(tokenizer, LONG_QUERY), ids(tokenizer, LONG_TOPIC)
    assert len(q_full) > QUERY_MAX_TOKENS and len(t_full) > MAX_LENGTH  # both really long
    q, t, cut = cut_pair(q_full, t_full, n_special=4)
    pair = build_pair(tokenizer.cls_token_id, tokenizer.sep_token_id, q, t)
    # query 256 + topic (512 - 4 - 256 = 252) + 4 special = 512.
    assert (len(q), len(t), len(pair)) == (256, 252, MAX_LENGTH)
    assert q == q_full[:256] and t == t_full[:252]  # both cut from the END
    assert cut.query_cut and cut.topic_cut
    # The special tokens sit exactly where the layout puts them.
    sep = tokenizer.sep_token_id
    assert pair[0] == tokenizer.cls_token_id
    assert pair[1 + 256 : 1 + 256 + 2] == [sep, sep] and pair[-1] == sep


def test_short_query_gives_the_topic_the_rest(tokenizer: Any) -> None:
    q_full = ids(tokenizer, "Encrypt data at rest")
    t_full = ids(tokenizer, LONG_TOPIC)
    q, t, cut = cut_pair(q_full, t_full, n_special=4)
    assert q == q_full and not cut.query_cut
    assert len(t) == MAX_LENGTH - 4 - len(q_full)
    assert len(build_pair(tokenizer.cls_token_id, tokenizer.sep_token_id, q, t)) == MAX_LENGTH


def test_padding_a_batch_of_pairs(tokenizer: Any) -> None:
    short = build_pair(tokenizer.cls_token_id, tokenizer.sep_token_id, [100], [200])
    longer = build_pair(tokenizer.cls_token_id, tokenizer.sep_token_id, [100, 101, 102], [200])
    batch = tokenizer.pad({"input_ids": [short, longer]})
    assert [len(x) for x in batch["input_ids"]] == [len(longer), len(longer)]
    assert batch["attention_mask"][0] == [1] * len(short) + [0] * (len(longer) - len(short))
