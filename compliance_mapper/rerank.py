"""Re-rank retrieved topics with a cross-encoder (BAAI/bge-reranker-base).

Why: the retriever embeds the query and each topic SEPARATELY and compares the vectors.
A cross-encoder reads the query and one topic text TOGETHER and outputs one relevance
score, so it can notice word-level matches between the two. It is too slow to score all
522 topics, so it only re-orders the top-N candidates of the retriever.

Input length (the same rule for every run):
- at most MAX_LENGTH = 512 tokens per (query, topic) pair, the model's limit;
- the query keeps at most QUERY_MAX_TOKENS = 256 tokens (cut from the end);
- the topic text gets the rest: 512 - special tokens - query tokens (cut from the end).
Cutting is done here on token ids, not left to a library default, so it can be stated
exactly and counted.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

MAX_LENGTH = 512
QUERY_MAX_TOKENS = 256
RERANKER_MODEL = "BAAI/bge-reranker-base"
RERANKER_REVISION = "2cfc18c9415c"  # pinned Hugging Face commit (prefix)


@dataclass(frozen=True)
class PairCut:
    """Token counts for one (query, topic) pair before and after cutting."""

    query_tokens: int
    query_kept: int
    topic_tokens: int
    topic_kept: int

    @property
    def query_cut(self) -> bool:
        """True if the query lost tokens."""
        return self.query_kept < self.query_tokens

    @property
    def topic_cut(self) -> bool:
        """True if the topic text lost tokens."""
        return self.topic_kept < self.topic_tokens


def topic_budget(query_kept: int, n_special: int, max_length: int = MAX_LENGTH) -> int:
    """How many topic tokens fit after the (already cut) query and the special tokens."""
    budget = max_length - n_special - query_kept
    if budget <= 0:
        raise ValueError("no room left for the topic text")
    return budget


def cut_pair(
    query_ids: Sequence[int],
    topic_ids: Sequence[int],
    n_special: int,
    max_length: int = MAX_LENGTH,
    query_max: int = QUERY_MAX_TOKENS,
) -> tuple[list[int], list[int], PairCut]:
    """Cut a query and a topic text (token ids, no special tokens) to fit in max_length.

    The query is cut to query_max first; the topic text then gets what is left. Both are
    cut from the end, keeping their beginning (the topic name is at the start).
    """
    q = list(query_ids[:query_max])
    t = list(topic_ids[: topic_budget(len(q), n_special, max_length)])
    return q, t, PairCut(len(query_ids), len(q), len(topic_ids), len(t))


def build_pair(
    cls_id: int, sep_id: int, query_ids: Sequence[int], topic_ids: Sequence[int]
) -> list[int]:
    """Lay out one (query, topic) pair the way XLM-RoBERTa expects: <s> q </s></s> t </s>.

    That is 4 special tokens, matching num_special_tokens_to_add(pair=True). The ids are
    cut BEFORE this (cut_pair), so the layout never changes the truncation rule.
    BgeReranker checks at load time that this equals the tokenizer's own pair encoding.
    """
    return [cls_id, *query_ids, sep_id, sep_id, *topic_ids, sep_id]


def check_pair_layout(tokenizer: Any) -> None:
    """Fail loudly unless build_pair gives exactly the tokenizer's own pair encoding.

    tokenizer(query, topic) is the library's supported way to encode a pair; we compare
    against it on a short sample (no truncation involved) so a tokenizer whose layout
    differs can never be used silently.
    """
    query, topic = "verify the session", "Session management"
    expected = tokenizer(query, topic)["input_ids"]
    q = tokenizer(query, add_special_tokens=False)["input_ids"]
    t = tokenizer(topic, add_special_tokens=False)["input_ids"]
    built = build_pair(tokenizer.cls_token_id, tokenizer.sep_token_id, q, t)
    if built != expected or tokenizer.num_special_tokens_to_add(pair=True) != 4:
        raise RuntimeError(f"pair layout mismatch: built {built}, tokenizer {expected}")


def rerank_order(
    candidates: Sequence[tuple[str, float]], scores: Sequence[float], top_n: int
) -> list[tuple[str, float]]:
    """Re-order the first top_n candidates by reranker score; keep the rest after them.

    candidates are the retriever's (cre_id, score) list, best first; scores[i] is the
    reranker's score of candidates[i] (only the first top_n are used). Ties are broken by
    cre_id. Candidates past top_n keep their retriever order and score, after the
    reranked ones, so the list stays complete.
    """
    head = [(candidates[i][0], float(scores[i])) for i in range(min(top_n, len(candidates)))]
    head.sort(key=lambda item: (-item[1], item[0]))
    return head + list(candidates[top_n:])


def reranker_ranking(scored: Sequence[tuple[str, float]]) -> list[str]:
    """Topic ids ordered by reranker score, best first; ties broken by cre_id.

    `scored` is every candidate with its reranker score (any order). Used by the step-3b
    variant, which fuses this ranking with the retriever's ranking by RRF.
    """
    return [cre_id for cre_id, _ in sorted(scored, key=lambda item: (-item[1], item[0]))]


class BgeReranker:
    """BAAI/bge-reranker-base as a cross-encoder: fp16 on MPS, fp32 on CPU, lazy import.

    Uses transformers directly so the truncation rule above is applied exactly.
    """

    def __init__(
        self,
        model_name: str = RERANKER_MODEL,
        revision: str = RERANKER_REVISION,
        batch_size: int = 16,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        dtype = torch.float16 if self.device == "mps" else torch.float32
        self.tokenizer: Any = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.model: Any = AutoModelForSequenceClassification.from_pretrained(
            model_name, revision=revision, dtype=dtype
        ).to(self.device)
        self.model.eval()
        self.batch_size = batch_size
        check_pair_layout(self.tokenizer)
        self.n_special = int(self.tokenizer.num_special_tokens_to_add(pair=True))
        self.cls_id = int(self.tokenizer.cls_token_id)
        self.sep_id = int(self.tokenizer.sep_token_id)

    def token_ids(self, text: str) -> list[int]:
        """Token ids of a text without special tokens."""
        ids: list[int] = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return ids

    def score(self, query: str, topic_texts: Sequence[str]) -> tuple[list[float], list[PairCut]]:
        """Score one query against several topic texts; also return how each pair was cut."""
        query_ids = self.token_ids(query)
        inputs, cuts = [], []
        for text in topic_texts:
            q, t, cut = cut_pair(query_ids, self.token_ids(text), self.n_special)
            inputs.append(build_pair(self.cls_id, self.sep_id, q, t))
            cuts.append(cut)
        scores: list[float] = []
        for start in range(0, len(inputs), self.batch_size):
            batch = self.tokenizer.pad(
                {"input_ids": inputs[start : start + self.batch_size]}, return_tensors="pt"
            ).to(self.device)
            with self.torch.no_grad():
                logits = self.model(**batch).logits.view(-1).float()
            scores.extend(float(x) for x in logits.cpu())
        return scores, cuts
