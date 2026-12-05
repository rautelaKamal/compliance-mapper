"""Step 6: fine-tune BAAI/bge-m3 on the training pairs, on a free cloud GPU (Kaggle or Colab).

Plan and rules: docs/STEP6.md (owner, 2026-12-05). How to run it: step6/README.md.
Run from the repo root (no install needed: `python -m` puts the repo on sys.path):

  python -m scripts.train_step6 --stage check                    # data checks only, no torch
  python -m scripts.train_step6 --stage smoke --output-dir OUT   # 5-minute trial on the GPU
  python -m scripts.train_step6 --stage all   --output-dir OUT   # mine + grid + seeds

Stages: mine (hard negatives + base model's validation score), grid (6 runs, seed 1, the
pick becomes seed 1), seeds (seeds 2 and 3 with the picked settings), all (the three in a
row). Small JSON files go to --output-dir; model folders to --work-dir; each seed is
zipped into --output-dir and, if an HF_TOKEN is set, pushed to a PRIVATE Hub repo.

Everything that is not training or encoding is a small pure function, importable without
torch, sentence-transformers or datasets (tests/test_step6_train.py). Those libraries
are imported inside the few functions that use the GPU.
"""

import argparse
import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from compliance_mapper.metrics import mean_recall_at_k, rank_results

# --- The recipe (docs/STEP6.md; declared before any training) ---------------------------

# The base model, pinned exactly as compliance_mapper/eval_gate.py pins it. Copied, not
# imported: eval_gate imports psycopg, which the GPU notebook does not install. A test
# checks that the two copies are equal.
BASE_MODEL_ID = "BAAI/bge-m3"
BASE_MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
BASE_MODEL_FILES = (
    "modules.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
    "config.json",
    "pytorch_model.bin",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
)

MAX_SEQ_LENGTH = 512  # the same as every scored run (BgeM3Embedder's default)
BATCH_SIZE = 32
MINI_BATCH_SIZE = 8  # memory only: the cached loss gives the same loss for any mini-batch size
LOSS_SCALE = 20.0  # sentence-transformers' default scale (temperature 0.05), cosine similarity
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.0  # stated explicitly so the manifest does not depend on a library default
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPSILON = 1e-8
MAX_GRAD_NORM = 1.0
# AdamW as one fused CUDA kernel (transformers' default on torch >= 2.8): the same update
# as torch.optim.AdamW, without the temporary copies of the "foreach" version (T4 memory).
OPTIMIZER = "adamw_torch_fused"
LOGGING_STEPS = 5

GRID_EPOCHS = (1, 2, 3)
GRID_LEARNING_RATES = (1e-5, 2e-5)
GRID_SEED = 1
SPREAD_SEEDS = (2, 3)

HARD_NEGATIVE_TOP_N = 50
VAL_K = 10
ENCODE_BATCH_SIZE = 32

# The smoke stage: a short trial on the real GPU before the hour-long run. It trains on the
# train pairs with the LONGEST positive topic texts, so its peak memory is the worst case.
SMOKE_TRAIN_PAIRS = 64
SMOKE_VAL_SECTIONS = 16

# Versions the laptop will load the model with (uv.lock), and the two training-only
# libraries (step6/README.md says why these versions). Checked before any GPU work.
PINNED_VERSIONS = {
    "sentence-transformers": "6.3.0",
    "transformers": "5.24.1",
    "datasets": "5.0.1",
    "accelerate": "1.16.0",
}
RECORDED_PACKAGES = (
    "torch",
    "transformers",
    "sentence-transformers",
    "datasets",
    "accelerate",
    "huggingface-hub",
    "tokenizers",
    "safetensors",
    "numpy",
)

# The owner's existing private model repo (owner, 2026-12-06). The tokens are fine-grained
# and scoped to it alone: the write token cannot create repos, so the script never does.
DEFAULT_HUB_REPO = "kamalsky1/compliance-mapper-bge-m3-ft"
VAL_METRIC = (
    "dense-only recall@10: the model being evaluated embeds each validation section's text "
    "and every topic text of corpus_for(topics, None, validation_standards); topics are "
    "ranked by cosine similarity (ties by cre_id); recall@10 = share of the section's "
    "gold_cre_ids in the top 10 (compliance_mapper.metrics.recall_at_k), averaged over "
    "validation sections. No full-text search, no RRF."
)


# --- Hashes and files --------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a file, read in 1 MB chunks so a 1 GB weight file fits in RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(folder: Path) -> dict[str, str]:
    """Return {path relative to folder: SHA-256} for every file under folder, sorted.

    Used for the saved model folder, so the laptop can check every file it loads (the
    weight file model.safetensors, and the tokenizer and config files next to it).
    """
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    return {p.relative_to(folder).as_posix(): sha256_file(p) for p in files}


def write_json(path: Path, data: Any) -> None:
    """Write data as indented, key-sorted JSON (stable diffs, easy to read)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    """Read one JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def zip_folder(folder: Path, zip_path: Path) -> None:
    """Zip folder into zip_path; entries start with the folder's name (unzip gives seed-1/...).

    ZIP_STORED (no compression): fp16 weights barely compress, and storing is much faster.
    """
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            archive.write(path, arcname=f"{folder.name}/{path.relative_to(folder).as_posix()}")


# --- Data checks (before anything is loaded on the GPU) ----------------------------------


def declared_sha256(data_manifest: dict[str, Any], file_name: str) -> str:
    """Return the SHA-256 that step6/data/manifest.json declares for one data file."""
    return str(data_manifest["files"][file_name]["sha256"])


def check_data_hashes(data_manifest: dict[str, Any], actual: dict[str, str]) -> None:
    """Refuse (ValueError) if any data file's SHA-256 differs from the data manifest.

    actual is {file name: SHA-256 of the file on disk}. A mismatch means the data is not
    the data that was built and reviewed, so nothing may be trained on it.
    """
    for file_name, sha in sorted(actual.items()):
        expected = declared_sha256(data_manifest, file_name)
        if sha != expected:
            raise ValueError(f"{file_name}: SHA-256 {sha} but the data manifest says {expected}")


def split_pairs(pairs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (train pairs, val pairs); refuse a pair whose split is neither."""
    unknown = sorted({p["split"] for p in pairs} - {"train", "val"})
    if unknown:
        raise ValueError(f"unknown split values: {unknown}")
    return [p for p in pairs if p["split"] == "train"], [p for p in pairs if p["split"] == "val"]


def check_standards(
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    validation_standards: frozenset[str],
    excluded: frozenset[str],
) -> None:
    """Refuse (ValueError) data that would leak into validation or use an excluded standard.

    Validation holds out WHOLE standards, so a train pair from a validation standard (or
    a val pair from another standard) would mix the two. An excluded standard (the eval
    standards and the licence-restricted ones) must never be an anchor.
    """
    train_standards = {p["standard"] for p in train}
    val_standards = {p["standard"] for p in val}
    if train_standards & validation_standards:
        mixed = sorted(train_standards & validation_standards)
        raise ValueError(f"train pairs from validation standards: {mixed}")
    if val_standards != set(validation_standards):
        raise ValueError(
            f"val pairs come from {sorted(val_standards)}, not {sorted(validation_standards)}"
        )
    used_excluded = (train_standards | val_standards) & excluded
    if used_excluded:
        raise ValueError(f"pairs from excluded standards: {sorted(used_excluded)}")


def check_topic_sections(topics: list[dict[str, Any]], excluded: frozenset[str]) -> None:
    """Refuse (ValueError) topics.jsonl if a topic holds a section of an excluded standard.

    corpus_for only removes the validation standards and the anchor's own standard, so
    an excluded standard's text in topics.jsonl would reach the topic texts.
    """
    found = sorted({s["standard"] for t in topics for s in t["sections"]} & excluded)
    if found:
        raise ValueError(f"topics.jsonl holds sections of excluded standards: {found}")


def section_key(pair: dict[str, Any]) -> str:
    """Return a section's key, '<standard>:<section id>' (the eval case id format)."""
    return f"{pair['standard']}:{pair['section_id']}"


def val_sections(val_pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group val pairs into one entry per section: {key, anchor, gold_cre_ids}, sorted by key.

    All pairs of a section must agree on its text and its gold topics; anything else is a
    data bug, so it raises ValueError instead of picking one.
    """
    by_key: dict[str, dict[str, Any]] = {}
    for pair in val_pairs:
        key = section_key(pair)
        entry = {"key": key, "anchor": pair["anchor"], "gold_cre_ids": sorted(pair["gold_cre_ids"])}
        if key in by_key and by_key[key] != entry:
            raise ValueError(f"val pairs of {key} disagree on the text or the gold topics")
        by_key[key] = entry
    return [by_key[key] for key in sorted(by_key)]


def check_positive_is_gold(pairs: list[dict[str, Any]]) -> None:
    """Refuse (ValueError) a pair whose own topic is not among its section's gold topics."""
    bad = [section_key(p) for p in pairs if p["cre_id"] not in p["gold_cre_ids"]]
    if bad:
        raise ValueError(f"{len(bad)} pairs whose cre_id is not in gold_cre_ids, e.g. {bad[0]}")


# --- The topic tree and hard negatives ---------------------------------------------------


def parents_by_topic(topics: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Return {cre_id: its direct parents} from topics.jsonl rows."""
    return {t["cre_id"]: list(t["parent_cre_ids"]) for t in topics}


def related_topics(gold_ids: Iterable[str], parents: dict[str, list[str]]) -> set[str]:
    """Return the gold topics plus every direct parent and direct child of a gold topic.

    The tree is stored child -> parents, so a topic's children are the topics that list
    it as a parent. Such a close relative is not a clear negative, so it is never one.
    (compliance_mapper.metrics.direct_neighbours computes the same neighbours.)
    """
    gold = set(gold_ids)
    related = set(gold)
    for cre_id, cre_parents in parents.items():
        if cre_id in gold:
            related.update(cre_parents)
        if gold.intersection(cre_parents):
            related.add(cre_id)
    return related


def choose_negative(
    ranked_ids: Sequence[str], gold_ids: Iterable[str], related: set[str], top_n: int
) -> tuple[str, int, bool]:
    """Return (negative cre_id, its 1-based rank, fell_back) for one training pair.

    The negative is the highest-ranked topic in the top top_n that is not in related (gold
    topics and their direct parents and children). If every top-n topic is related, it
    falls back to the highest-ranked non-gold topic. Raises ValueError if every ranked
    topic is gold (no negative exists).
    """
    for rank, cre_id in enumerate(ranked_ids[:top_n], start=1):
        if cre_id not in related:
            return cre_id, rank, False
    gold = set(gold_ids)
    for rank, cre_id in enumerate(ranked_ids, start=1):
        if cre_id not in gold:
            return cre_id, rank, True
    raise ValueError("every ranked topic is gold: no negative exists")


def unique_texts(groups: Iterable[Iterable[str]]) -> list[str]:
    """Return every distinct text of the groups once, in first-seen order.

    Most topic texts are identical across the per-standard corpora (a topic changes only
    if it has a section of the left-out standard), so each is embedded once.
    """
    return list(dict.fromkeys(text for group in groups for text in group))


def rank_topics(query: np.ndarray, topic_ids: Sequence[str], matrix: np.ndarray) -> list[str]:
    """Return topic_ids ranked by cosine similarity to query, best first, ties by cre_id.

    Rows of matrix and query are unit-length (the model normalises), so the dot product
    is the cosine similarity. rank_results breaks ties by cre_id, so the order is fixed.
    """
    scores = matrix @ query
    ranked = rank_results(list(zip(topic_ids, scores.tolist(), strict=True)))
    return [cre_id for cre_id, _ in ranked]


def corpus_matrix(
    corpus: dict[str, str], vectors: dict[str, np.ndarray]
) -> tuple[list[str], np.ndarray]:
    """Return (sorted topic ids, their stacked vectors) for one corpus {cre_id: text}."""
    topic_ids = sorted(corpus)
    return topic_ids, np.stack([vectors[corpus[cre_id]] for cre_id in topic_ids])


def mine_from_vectors(
    train_pairs: list[dict[str, Any]],
    corpora: dict[str, dict[str, str]],
    vectors: dict[str, np.ndarray],
    parents: dict[str, list[str]],
    top_n: int,
) -> list[dict[str, Any]]:
    """Pick one hard negative per train pair from precomputed base-model vectors.

    corpora is {standard: corpus_for(topics, standard, validation_standards)} and vectors
    is {text: unit vector}. Each pair's anchor is ranked against its own standard's corpus
    and choose_negative applies the rule. Returns one record per pair, in pair order, with
    ids only (no text).
    """
    matrices = {standard: corpus_matrix(corpus, vectors) for standard, corpus in corpora.items()}
    records: list[dict[str, Any]] = []
    for pair in train_pairs:
        topic_ids, matrix = matrices[pair["standard"]]
        ranked = rank_topics(vectors[pair["anchor"]], topic_ids, matrix)
        related = related_topics(pair["gold_cre_ids"], parents)
        negative, rank, fell_back = choose_negative(ranked, pair["gold_cre_ids"], related, top_n)
        records.append(
            {
                "standard": pair["standard"],
                "section_id": pair["section_id"],
                "cre_id": pair["cre_id"],
                "negative_cre_id": negative,
                "negative_rank": rank,
                "fell_back": fell_back,
            }
        )
    return records


def section_recall_from_vectors(
    sections: list[dict[str, Any]], corpus: dict[str, str], vectors: dict[str, np.ndarray], k: int
) -> float:
    """Return dense recall@k averaged over sections (VAL_METRIC), from precomputed vectors.

    Each section's text is ranked against every topic of the validation corpus by cosine
    similarity; mean_recall_at_k is the project's own metric (share of gold in the top k).
    """
    topic_ids, matrix = corpus_matrix(corpus, vectors)
    ranked = [rank_topics(vectors[s["anchor"]], topic_ids, matrix) for s in sections]
    return mean_recall_at_k(ranked, [s["gold_cre_ids"] for s in sections], k)


# --- Training rows and the false-negative mask -------------------------------------------


def build_triplets(
    train_pairs: list[dict[str, Any]],
    negatives: list[dict[str, Any]],
    corpora: dict[str, dict[str, str]],
) -> dict[str, list[str]]:
    """Return the training columns {anchor, positive, negative}, one row per train pair.

    The positive and the negative are topic texts from the corpus of the anchor's own
    standard (that standard's sections left out). negatives must be mine_from_vectors'
    records for the same pairs in the same order; anything else raises ValueError.
    """
    if len(negatives) != len(train_pairs):
        raise ValueError(f"{len(negatives)} negatives for {len(train_pairs)} pairs")
    columns: dict[str, list[str]] = {"anchor": [], "positive": [], "negative": []}
    for pair, record in zip(train_pairs, negatives, strict=True):
        same = (record["standard"], record["section_id"], record["cre_id"])
        if same != (pair["standard"], pair["section_id"], pair["cre_id"]):
            raise ValueError(f"negatives are not in pair order at {section_key(pair)}")
        corpus = corpora[pair["standard"]]
        columns["anchor"].append(pair["anchor"])
        columns["positive"].append(corpus[pair["cre_id"]])
        columns["negative"].append(corpus[record["negative_cre_id"]])
    return columns


@dataclass(frozen=True)
class RowTopics:
    """The topic ids of one training row, for the false-negative mask.

    positive: the row's own topic. negative: its hard negative. gold: every expert topic
    of the row's section (none of them may count as a negative for the row's anchor).
    """

    positive: str
    negative: str
    gold: frozenset[str]


def row_topics(
    train_pairs: list[dict[str, Any]], negatives: list[dict[str, Any]]
) -> list[RowTopics]:
    """Return one RowTopics per training row; entry i belongs to the dataset's row i ("label")."""
    return [
        RowTopics(
            positive=pair["cre_id"],
            negative=record["negative_cre_id"],
            gold=frozenset(pair["gold_cre_ids"]),
        )
        for pair, record in zip(train_pairs, negatives, strict=True)
    ]


def false_negative_mask(batch_rows: Sequence[int], lookup: Sequence[RowTopics]) -> list[list[bool]]:
    """Return mask[i][j]: True if candidate j must not count as a negative for anchor i.

    batch_rows are the dataset row numbers of the batch, in batch order. The candidates
    are the columns of the loss's score matrix, in sentence-transformers' order: the
    batch's positives (columns 0..B-1), then its hard negatives (columns B..2B-1).
    Candidate j is masked when its topic is a gold topic of anchor i's section, except
    column i, the anchor's own positive (the right answer). The anchor's own hard
    negative (column B+i) is masked only if it is gold, which mining already prevents.
    """
    topics = [lookup[r].positive for r in batch_rows] + [lookup[r].negative for r in batch_rows]
    return [
        [j != i and topic in lookup[row].gold for j, topic in enumerate(topics)]
        for i, row in enumerate(batch_rows)
    ]


def mask_counts(mask: list[list[bool]]) -> tuple[int, int]:
    """Return (masked candidates, anchors with at least one masked candidate) of one batch."""
    return sum(sum(row) for row in mask), sum(1 for row in mask if any(row))


def masking_per_epoch(
    batch_log: list[dict[str, Any]], steps_per_epoch: int, n_rows: int
) -> list[dict[str, Any]]:
    """Return, per epoch, what the masked loss saw: batches, rows trained, masked candidates.

    batch_log has one entry per training batch, in order ({rows, masked, anchors_masked}).
    The trainer runs exactly steps_per_epoch batches per epoch, so batch k belongs to epoch
    k // steps_per_epoch. rows_not_trained counts rows that no batch of the epoch held:
    NO_DUPLICATES can need more batches than the trainer takes (step6/README.md).
    """
    epochs: list[dict[str, Any]] = []
    for start in range(0, len(batch_log), steps_per_epoch):
        chunk = batch_log[start : start + steps_per_epoch]
        trained = {row for entry in chunk for row in entry["rows"]}
        epochs.append(
            {
                "epoch": start // steps_per_epoch + 1,
                "batches": len(chunk),
                "rows_trained": len(trained),
                "rows_not_trained": n_rows - len(trained),
                "masked_candidates": sum(entry["masked"] for entry in chunk),
                "anchors_with_masked_candidates": sum(entry["anchors_masked"] for entry in chunk),
            }
        )
    return epochs


def make_masked_loss_class() -> Any:
    """Return MaskedCachedMNRL: 6.3.0's cached MNRL loss with a false-negative mask.

    The subclass overrides calculate_loss, the one method of CachedMultipleNegativesRankingLoss
    that builds the anchor-vs-candidate score matrix. In training, gradient caching calls
    it once per batch (with_backward=True): that one call gives both the loss value and the
    embedding gradients that the second, gradient pass replays; evaluation calls it
    without backward. So the mask reaches the loss and the gradients alike. The override
    is the parent's code for its default settings (one direction, one softmax, no hardness
    weighting, one device; __init__ refuses others) plus one masked_fill. A local test
    checks that it equals the parent exactly when nothing is masked.
    Built inside this function so the module imports without torch and
    sentence-transformers.
    """
    import torch

    losses = importlib.import_module("sentence_transformers.sentence_transformer.losses")
    base: Any = losses.CachedMultipleNegativesRankingLoss

    class MaskedCachedMNRL(base):  # type: ignore[misc]
        """CachedMultipleNegativesRankingLoss whose anchors never see a gold topic as a negative."""

        def __init__(
            self, model: Any, lookup: Sequence[RowTopics], scale: float, mini_batch_size: int
        ) -> None:
            """Wrap the parent loss; lookup[i] holds the topic ids of the dataset's row i."""
            super().__init__(model, scale=scale, mini_batch_size=mini_batch_size)
            settings = (self.directions, self.partition_mode, self.hardness_mode)
            if settings != (("query_to_doc",), "joint", None) or self.gather_across_devices:
                raise ValueError("MaskedCachedMNRL implements the parent's default settings only")
            self.lookup = list(lookup)
            self.batch_log: list[dict[str, Any]] = []

        def masked_scores(self, queries: Any, docs: Any, blocked: Any) -> Any:
            """Return scale * cos_sim(queries, docs) with blocked entries set to -inf.

            A -inf score adds exp(-inf) = 0 to the softmax and gets no gradient, so a
            blocked candidate simply does not exist for that anchor.
            """
            scores = self.similarity_fct(queries, docs) * self.scale
            return scores.masked_fill(blocked, -torch.inf)

        def calculate_loss(
            self, reps: list[list[Any]], labels: Any = None, *, with_backward: bool = False
        ) -> Any:
            """The parent's InfoNCE loss over masked scores, in chunks of mini_batch_size anchors.

            labels are the batch's dataset row numbers (the "label" column). Per anchor:
            loss = logsumexp(its masked scores) - score of its own positive (column = its
            position in the batch); the mean over the batch is summed from the chunks.
            """
            if labels is None:
                raise ValueError("MaskedCachedMNRL needs the 'label' column (row numbers)")
            queries = torch.cat(reps[0])
            docs = torch.cat([torch.cat(column) for column in reps[1:]])
            batch_size = len(queries)
            rows = [int(row) for row in labels.tolist()]
            mask = false_negative_mask(rows, self.lookup)
            blocked = torch.tensor(mask, dtype=torch.bool, device=queries.device)
            if tuple(blocked.shape) != (batch_size, len(docs)):
                raise ValueError("expected (anchor, positive, negative) rows")
            chunk_losses = []
            for begin in range(0, batch_size, self.mini_batch_size):
                end = min(begin + self.mini_batch_size, batch_size)
                scores = self.masked_scores(queries[begin:end], docs, blocked[begin:end])
                own = torch.arange(begin, end, device=queries.device)
                positive = scores[torch.arange(end - begin, device=queries.device), own]
                per_anchor = torch.logsumexp(scores, dim=1) - positive
                chunk_loss = per_anchor.mean() * (end - begin) / batch_size
                if with_backward:
                    chunk_loss.backward()
                    chunk_loss = chunk_loss.detach()
                chunk_losses.append(chunk_loss)
            if with_backward:
                masked, anchors = mask_counts(mask)
                self.batch_log.append({"rows": rows, "masked": masked, "anchors_masked": anchors})
            return sum(chunk_losses)

    return MaskedCachedMNRL


# --- The grid and the selection rule -----------------------------------------------------


def grid_configs() -> list[dict[str, Any]]:
    """Return the 6 declared grid points, epochs outer, learning rate inner, all seed 1."""
    return [
        {"epochs": epochs, "learning_rate": lr, "seed": GRID_SEED}
        for epochs in GRID_EPOCHS
        for lr in GRID_LEARNING_RATES
    ]


def selection_key(run: dict[str, Any]) -> tuple[float, int, float]:
    """Sort key of the selection rule: higher val recall@10, then fewer epochs, then lower lr.

    recall is rounded to 12 decimals so two runs with the same hits tie exactly even if
    their float sums were added in a different order.
    """
    return (-round(run["val_recall_at_10"], 12), run["epochs"], run["learning_rate"])


def select_config(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the run the declared rule picks (selection_key); raises ValueError if none."""
    if not runs:
        raise ValueError("no grid runs to select from")
    return min(runs, key=selection_key)


def smoke_subset(
    train_pairs: list[dict[str, Any]], corpora: dict[str, dict[str, str]], n: int
) -> list[dict[str, Any]]:
    """Return the n train pairs with the longest positive topic texts (ties: pair order).

    The smoke run trains on these, so its peak GPU memory is close to the worst case.
    """
    lengths = [len(corpora[p["standard"]][p["cre_id"]]) for p in train_pairs]
    order = sorted(range(len(train_pairs)), key=lambda i: (-lengths[i], i))
    return [train_pairs[i] for i in sorted(order[:n])]


# --- Environment checks and the manifest -------------------------------------------------


def package_versions(names: Iterable[str]) -> dict[str, str | None]:
    """Return {package: installed version or None} from the installed distributions."""
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def check_pinned_versions(found: dict[str, str | None]) -> None:
    """Refuse (ValueError) if a pinned package is missing or at another version.

    The laptop loads the model with the same sentence-transformers and transformers, and
    the training libraries are pinned so a rerun installs the same code.
    """
    wrong = {n: found.get(n) for n, v in PINNED_VERSIONS.items() if found.get(n) != v}
    if wrong:
        raise ValueError(f"pinned versions {PINNED_VERSIONS} but found {wrong}")


def gpu_supported(capability: tuple[int, int], arch_list: Sequence[str]) -> bool:
    """True if this torch build has kernels for a GPU of this compute capability.

    A CUDA build runs on GPUs at or above its lowest compiled architecture (sm_75 = 7.5
    for a T4). Builds for CUDA 13 start at sm_75, so an older GPU (P100 = 6.0) cannot run.
    """
    compiled = [a for a in arch_list if re.fullmatch(r"sm_\d+", a)]
    if not compiled:
        return False
    lowest = min(int(a[3:]) for a in compiled)
    return capability[0] * 10 + capability[1] >= lowest


def recipe(mini_batch_size: int) -> dict[str, Any]:
    """Return every training setting, for the manifest (docs/STEP6.md)."""
    return {
        "loss": "CachedMultipleNegativesRankingLoss",
        "loss_scale": LOSS_SCALE,
        "similarity": "cosine",
        "hard_negatives_per_pair": 1,
        "batch_size": BATCH_SIZE,
        "mini_batch_size": mini_batch_size,
        "batch_sampler": "no_duplicates (sentence-transformers BatchSamplers.NO_DUPLICATES)",
        "false_negative_mask": (
            "MaskedCachedMNRL (scripts/train_step6.py): for each anchor, every in-batch "
            "candidate (other rows' positives, every row's hard negative) whose topic is a "
            "gold topic of the anchor's section gets score -inf, except the anchor's own "
            "positive; scale, similarity and mini-batch size unchanged"
        ),
        "max_seq_length": MAX_SEQ_LENGTH,
        "prompts": None,
        "optimizer": f"{OPTIMIZER} (AdamW)",
        "adam_betas": [ADAM_BETA1, ADAM_BETA2],
        "adam_epsilon": ADAM_EPSILON,
        "weight_decay": WEIGHT_DECAY,
        "max_grad_norm": MAX_GRAD_NORM,
        "lr_scheduler": "linear",
        "warmup_ratio": WARMUP_RATIO,
        "mixed_precision": "fp16",
        "grid": {"epochs": list(GRID_EPOCHS), "learning_rates": list(GRID_LEARNING_RATES)},
        "grid_seed": GRID_SEED,
        "spread_seeds": list(SPREAD_SEEDS),
        "selection_rule": "highest val recall@10; tie -> fewer epochs, then lower learning rate",
        "val_metric": VAL_METRIC,
        "hard_negative_rule": (
            f"base model, before training: highest-ranked topic in the top "
            f"{HARD_NEGATIVE_TOP_N} of the anchor's corpus that is neither gold nor a direct "
            "parent or child of a gold topic; else the highest-ranked non-gold topic"
        ),
        "retrained_on_train_plus_val": False,
    }


def build_manifest(
    *,
    seed: int,
    run: dict[str, Any],
    context: dict[str, Any],
    model_files: dict[str, str],
    smoke: bool,
) -> dict[str, Any]:
    """Return one seed's manifest: what was trained, on what, how, and what came out.

    context holds what all seeds share (data hashes, grid results, base score, hard
    negative counts, environment, recipe). It never holds a training text.
    """
    role = (
        "adoption candidate: the grid's pick, seed 1"
        if seed == GRID_SEED
        else "spread only: same settings as seed 1, never picked"
    )
    return {
        "created_by": "scripts/train_step6.py",
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "smoke": smoke,
        "seed": seed,
        "role": role,
        "base_model": {"id": BASE_MODEL_ID, "revision": BASE_MODEL_REVISION},
        "saved_dtype": "float16",
        "this_run": run,
        "model_files_sha256": model_files,
        **context,
    }


def git_commit(repo_root: Path) -> dict[str, Any]:
    """Return {commit, dirty} of the checkout the script runs from (None if not a git repo)."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": head, "dirty": bool(status.strip())}


def check_private_hub_repo(api: Any, repo_id: str) -> None:
    """Refuse unless the EXISTING Hub repo is private; never create a repo.

    Called before any GPU work, so a missing repo, a token that cannot read it, a network
    problem or a public repo stops the run at the start, not after hours of training.
    The owner's token is scoped to one existing repo and cannot create repos. Write access
    cannot be checked without writing; a failed upload later is logged and its zip kept
    (export_seed).
    """
    if api.model_info(repo_id).private is not True:
        raise ValueError(f"refusing to upload: Hub repo {repo_id} is not private")


def hub_token_problem(stage: str, token_present: bool, no_hub: bool) -> str | None:
    """Why this stage may not start without an HF token (None = it may start).

    A training stage (mine, grid, seeds, all) must be able to push the weights to the
    private Hub repo, the declared durable copy (docs/STEP6.md): without a token it stops
    before any GPU work, unless --no-hub says on purpose that only the output zips are
    wanted. The data check and the smoke run never push, so they may run without one
    (the smoke run still checks the repo when a token is there).
    """
    if stage in ("check", "smoke") or token_present or no_hub:
        return None
    return (
        "no HF_TOKEN: a training stage must push the weights to the private Hub repo. "
        "Attach the HF_TOKEN secret to this notebook (Kaggle: Add-ons > Secrets), or pass "
        "--no-hub on purpose to keep only the output zips"
    )


def push_seed_folder(api: Any, seed_dir: Path, repo_id: str) -> None:
    """Upload one seed folder to a PRIVATE Hub model repo; refuse if the repo is not private.

    api is a huggingface_hub.HfApi holding the token (never printed). The repo must
    already exist; it is checked again just before the upload, so nothing is ever
    uploaded to a public repo.
    """
    check_private_hub_repo(api, repo_id)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(seed_dir),
        path_in_repo=seed_dir.name,
        commit_message=f"step 6: {seed_dir.name}",
    )


# --- Loading the data (stdlib + compliance_mapper.training_pairs) ------------------------


@dataclass
class StepData:
    """The checked step-6 data: train pairs, validation sections, topics and their corpora."""

    train_pairs: list[dict[str, Any]]
    val_pairs: list[dict[str, Any]]
    sections: list[dict[str, Any]]
    topics: list[dict[str, Any]]
    validation_standards: frozenset[str]
    corpora: dict[str, dict[str, str]]
    val_corpus: dict[str, str]
    hashes: dict[str, str]


def load_step_data(data_dir: Path) -> StepData:
    """Read and check step6/data, then build every topic corpus (no torch involved).

    Refuses if a file's SHA-256 differs from step6/data/manifest.json, or if the standards
    break the validation or exclusion rules.
    """
    from compliance_mapper import training_pairs as tp

    pairs_path, topics_path = data_dir / tp.PAIRS_FILE, data_dir / tp.TOPICS_FILE
    hashes = {tp.PAIRS_FILE: sha256_file(pairs_path), tp.TOPICS_FILE: sha256_file(topics_path)}
    data_manifest = read_json(data_dir / tp.MANIFEST_FILE)
    check_data_hashes(data_manifest, hashes)
    validation = frozenset(data_manifest["validation"]["standards"])
    train, val = split_pairs(tp.read_pairs(pairs_path))
    topics = tp.read_training_topics(topics_path)
    check_standards(train, val, validation, tp.EXCLUDED_STANDARDS)
    check_topic_sections(topics, tp.EXCLUDED_STANDARDS)
    check_positive_is_gold(train + val)
    standards = sorted({p["standard"] for p in train})
    return StepData(
        train_pairs=train,
        val_pairs=val,
        sections=val_sections(val),
        topics=topics,
        validation_standards=validation,
        corpora={s: tp.corpus_for(topics, s, validation) for s in standards},
        val_corpus=tp.corpus_for(topics, None, validation),
        hashes=hashes,
    )


def smoke_data(data: StepData) -> StepData:
    """Return the smoke stage's small copy of data (longest positives, first val sections)."""
    train = smoke_subset(data.train_pairs, data.corpora, SMOKE_TRAIN_PAIRS)
    return StepData(
        train_pairs=train,
        val_pairs=data.val_pairs,
        sections=data.sections[:SMOKE_VAL_SECTIONS],
        topics=data.topics,
        validation_standards=data.validation_standards,
        corpora={s: data.corpora[s] for s in sorted({p["standard"] for p in train})},
        val_corpus=data.val_corpus,
        hashes=data.hashes,
    )


def data_summary(data: StepData) -> dict[str, Any]:
    """Return the data counts and hashes recorded in every manifest."""
    return {
        "pairs_sha256": data.hashes["pairs.jsonl"],
        "topics_sha256": data.hashes["topics.jsonl"],
        "train_pairs": len(data.train_pairs),
        "train_sections": len({section_key(p) for p in data.train_pairs}),
        "train_standards": sorted({p["standard"] for p in data.train_pairs}),
        "val_pairs": len(data.val_pairs),
        "val_sections": len(data.sections),
        "validation_standards": sorted(data.validation_standards),
        "topics": len(data.topics),
    }


# --- GPU work (torch, sentence-transformers and datasets are imported only here) ---------


def prepare_gpu() -> dict[str, Any]:
    """Check the GPU machine and return its description for the manifest.

    One GPU only (Kaggle's T4 x2 would otherwise train data-parallel with a batch of 64),
    pinned package versions, and a GPU this torch build can run on. pin_gpu_environment()
    must have run before torch was imported.
    """
    versions = package_versions(RECORDED_PACKAGES)
    check_pinned_versions(versions)
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU: switch the notebook's accelerator to a GPU (T4)")
    if torch.cuda.device_count() != 1:
        raise SystemExit(f"{torch.cuda.device_count()} GPUs visible; set CUDA_VISIBLE_DEVICES=0")
    capability = torch.cuda.get_device_capability(0)
    if not gpu_supported(capability, torch.cuda.get_arch_list()):
        raise SystemExit(
            f"this torch build cannot run on {torch.cuda.get_device_name(0)}; use a T4"
        )
    return {
        "python": sys.version.split()[0],
        "packages": versions,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        "gpu_capability": f"{capability[0]}.{capability[1]}",
        "cuda_version": torch.version.cuda,
        "platform": "kaggle" if Path("/kaggle/working").is_dir() else "colab or other",
    }


def pin_gpu_environment() -> None:
    """Set the two CUDA environment variables; they only work before torch is imported.

    CUDA_VISIBLE_DEVICES=0: train on one GPU (prepare_gpu checks it). Expandable
    segments: less memory lost to fragmentation on a 15 GiB T4. A value already set by
    the caller is kept.
    """
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def download_base_model() -> Path:
    """Download the pinned base model files (only those sentence-transformers reads)."""
    from huggingface_hub import snapshot_download

    folder = snapshot_download(
        BASE_MODEL_ID, revision=BASE_MODEL_REVISION, allow_patterns=list(BASE_MODEL_FILES)
    )
    return Path(folder)


def load_model(folder: Path, fp16: bool) -> Any:
    """Load a sentence-transformers model on the GPU: fp32 to train, fp16 to encode.

    Training needs fp32 weights (mixed precision keeps fp32 masters). Encoding uses fp16,
    as the laptop does on Apple MPS, so validation scores the weights that are saved.
    """
    import torch
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(folder), device="cuda", model_kwargs={"dtype": torch.float32})
    model.max_seq_length = MAX_SEQ_LENGTH
    if fp16:
        model.half()
    return model


def free_gpu() -> None:
    """Release unreferenced GPU memory between runs (the next run starts from a clean GPU)."""
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def encode_texts(model: Any, texts: list[str]) -> dict[str, np.ndarray]:
    """Return {text: unit-length float32 vector}, encoded in batches of ENCODE_BATCH_SIZE."""
    vectors = model.encode(
        texts,
        batch_size=ENCODE_BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    matrix = np.asarray(vectors, dtype=np.float32)
    return {text: matrix[i] for i, text in enumerate(texts)}


def validation_recall(model: Any, data: StepData) -> float:
    """Return the model's dense validation recall@10 (VAL_METRIC)."""
    groups: list[Iterable[str]] = [[s["anchor"] for s in data.sections], data.val_corpus.values()]
    texts = unique_texts(groups)
    vectors = encode_texts(model, texts)
    return section_recall_from_vectors(data.sections, data.val_corpus, vectors, VAL_K)


def peak_memory_gib() -> dict[str, float]:
    """Return the peak GPU memory since the last reset (GiB): tensors and allocator total."""
    import torch

    return {
        "allocated": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "reserved": round(torch.cuda.max_memory_reserved() / 2**30, 2),
    }


def train_run(
    base_folder: Path,
    triplets: dict[str, list[str]],
    lookup: list[RowTopics],
    config: dict[str, Any],
    mini_batch_size: int,
    trainer_dir: Path,
) -> tuple[Any, dict[str, Any]]:
    """Train one model from the base weights; return (the fp32 model, the run's record).

    Seeds Python, numpy and torch (transformers.set_seed) and the trainer (seed and
    data_seed; NO_DUPLICATES' shuffle uses the trainer's seed, which is the same value).
    The dataset's "label" column is each row's number, so the masked loss can look up
    lookup[row]. Checkpoints are not saved; the caller saves the final model in fp16.
    """
    import torch
    from sentence_transformers import (
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.base.sampler import BatchSamplers
    from transformers import set_seed

    seed = config["seed"]
    set_seed(seed)
    model = load_model(base_folder, fp16=False)
    n_rows = len(triplets["anchor"])
    columns: dict[str, list[Any]] = {**triplets, "label": list(range(n_rows))}
    dataset = importlib.import_module("datasets").Dataset.from_dict(columns)
    loss = make_masked_loss_class()(
        model, lookup=lookup, scale=LOSS_SCALE, mini_batch_size=mini_batch_size
    )
    args = SentenceTransformerTrainingArguments(
        output_dir=str(trainer_dir),
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=config["learning_rate"],
        lr_scheduler_type="linear",
        warmup_steps=WARMUP_RATIO,  # transformers 5: a float below 1 is a ratio of all steps
        optim=OPTIMIZER,
        weight_decay=WEIGHT_DECAY,
        adam_beta1=ADAM_BETA1,
        adam_beta2=ADAM_BETA2,
        adam_epsilon=ADAM_EPSILON,
        max_grad_norm=MAX_GRAD_NORM,
        fp16=True,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        seed=seed,
        data_seed=seed,
        save_strategy="no",
        eval_strategy="no",
        logging_steps=LOGGING_STEPS,
        report_to="none",
        dataloader_drop_last=False,
    )
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=dataset, loss=loss)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    output = trainer.train()
    record = {
        "epochs": config["epochs"],
        "learning_rate": config["learning_rate"],
        "seed": seed,
        "training_loss": output.training_loss,
        "loss_log": [
            {"step": e["step"], "loss": e["loss"]} for e in trainer.state.log_history if "loss" in e
        ],
        "steps": output.global_step,
        "train_seconds": round(time.perf_counter() - started, 1),
        "peak_gpu_memory_gib": peak_memory_gib(),
        # NO_DUPLICATES advertises ceil(rows / batch) batches; the trainer runs that many.
        "masking": masking_per_epoch(loss.batch_log, math.ceil(n_rows / BATCH_SIZE), n_rows),
    }
    trainer.accelerator.free_memory()
    model.zero_grad(set_to_none=True)
    del trainer, loss
    free_gpu()
    return model, record


def save_fp16(model: Any, folder: Path) -> None:
    """Save the (already fp16) model as a sentence-transformers folder with safetensors.

    No model card: sentence-transformers would copy training examples into README.md.
    """
    if folder.exists():
        shutil.rmtree(folder)
    model.save_pretrained(str(folder), create_model_card=False, safe_serialization=True)


# --- The stages --------------------------------------------------------------------------


@dataclass
class Settings:
    """Command-line settings shared by the stages."""

    output_dir: Path
    work_dir: Path
    mini_batch_size: int
    hub_repo: str | None
    smoke: bool


def log(message: str) -> None:
    """Print a progress line at once (notebook logs show it while the run is going)."""
    print(f"[train_step6 {datetime.now(UTC).strftime('%H:%M:%S')}] {message}", flush=True)


def stage_check(data: StepData) -> None:
    """Print what the data checks found; nothing is loaded on a GPU."""
    summary = data_summary(data)
    for key in sorted(summary):
        log(f"{key}: {summary[key]}")
    log(f"train corpora: {len(data.corpora)} standards; val corpus: {len(data.val_corpus)} topics")


def stage_mine(
    settings: Settings, data: StepData, base_folder: Path, environment: dict[str, Any]
) -> None:
    """Mine one hard negative per train pair and score the base model on validation.

    Both use the base model in fp16. Writes hard_negatives.json (ids only, no text).
    """
    model = load_model(base_folder, fp16=True)
    base_recall = validation_recall(model, data)
    log(f"base model: validation recall@10 = {base_recall:.4f}")
    groups: list[Iterable[str]] = [[p["anchor"] for p in data.train_pairs]]
    groups += [corpus.values() for corpus in data.corpora.values()]
    texts = unique_texts(groups)
    vectors = encode_texts(model, texts)
    negatives = mine_from_vectors(
        data.train_pairs, data.corpora, vectors, parents_by_topic(data.topics), HARD_NEGATIVE_TOP_N
    )
    del model
    free_gpu()
    fallbacks = sum(1 for n in negatives if n["fell_back"])
    top_n = HARD_NEGATIVE_TOP_N
    log(f"hard negatives: {len(negatives)} pairs; {fallbacks} fell back (none in the top {top_n})")
    write_json(
        settings.output_dir / "hard_negatives.json",
        {
            "created_by": "scripts/train_step6.py (stage mine)",
            "smoke": settings.smoke,
            "data": data_summary(data),
            "base_model": {
                "id": BASE_MODEL_ID,
                "revision": BASE_MODEL_REVISION,
                "dtype": "float16",
            },
            "environment": environment,
            "base_model_val_recall_at_10": base_recall,
            "top_n": HARD_NEGATIVE_TOP_N,
            "fallback_count": fallbacks,
            "negatives": negatives,
        },
    )


def read_negatives(settings: Settings, data: StepData) -> dict[str, Any]:
    """Read the mine stage's output and refuse it if it was made from other data or mode."""
    mined = read_json(settings.output_dir / "hard_negatives.json")
    if mined["data"] != data_summary(data) or mined["smoke"] != settings.smoke:
        raise SystemExit("hard_negatives.json was made from other data or in another mode")
    return dict(mined)


def train_and_validate(
    settings: Settings,
    data: StepData,
    base_folder: Path,
    negatives: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Train one config, convert it to fp16 and score it; return (fp16 model, record)."""
    triplets = build_triplets(data.train_pairs, negatives, data.corpora)
    lookup = row_topics(data.train_pairs, negatives)
    model, record = train_run(
        base_folder,
        triplets,
        lookup,
        config,
        settings.mini_batch_size,
        settings.work_dir / "trainer",
    )
    model.half()
    record["val_recall_at_10"] = validation_recall(model, data)
    for epoch in record["masking"]:
        log(f"config {config}: {epoch}")
    log(f"config {config}: val recall@10 = {record['val_recall_at_10']:.4f}")
    log(f"config {config}: peak GPU memory {record['peak_gpu_memory_gib']} GiB")
    return model, record


def shared_context(
    mined: dict[str, Any], grid: dict[str, Any], environment: dict[str, Any], settings: Settings
) -> dict[str, Any]:
    """Return the manifest fields every seed shares (see build_manifest)."""
    return {
        "recipe": recipe(settings.mini_batch_size),
        "data": mined["data"],
        "hard_negatives": {
            "pairs": len(mined["negatives"]),
            "fallback_count": mined["fallback_count"],
            "top_n": mined["top_n"],
            "mined_with": "base model, fp16, before any training",
        },
        "base_model_val_recall_at_10": mined["base_model_val_recall_at_10"],
        "grid": grid["runs"],
        "selected_config": grid["selected"],
        "environment": environment,
        "repo": git_commit(Path(__file__).resolve().parents[1]),
        "hub_repo": settings.hub_repo,
    }


def export_seed(
    settings: Settings, seed: int, run: dict[str, Any], context: dict[str, Any]
) -> None:
    """Write one seed's manifest, zip its folder into the output dir, push it if a token is set."""
    seed_dir = settings.work_dir / f"seed-{seed}"
    manifest = build_manifest(
        seed=seed,
        run=run,
        context=context,
        model_files=sha256_tree(seed_dir / "model"),
        smoke=settings.smoke,
    )
    write_json(seed_dir / "manifest.json", manifest)
    write_json(settings.output_dir / f"step6-seed-{seed}-manifest.json", manifest)
    zip_folder(seed_dir, settings.output_dir / f"step6-seed-{seed}.zip")
    log(f"seed {seed}: zipped to {settings.output_dir / f'step6-seed-{seed}.zip'}")
    token = os.environ.get("HF_TOKEN")
    if settings.smoke or not token or settings.hub_repo is None:
        log(f"seed {seed}: not pushed to the Hub (smoke run, or no HF_TOKEN)")
        return
    from huggingface_hub import HfApi

    try:
        push_seed_folder(HfApi(token=token), seed_dir, settings.hub_repo)
    except Exception as exc:  # the zip is already saved: keep training the other seeds
        log(f"seed {seed}: Hub push FAILED ({type(exc).__name__}); its zip is kept in the output")
        return
    log(f"seed {seed}: pushed to the private Hub repo {settings.hub_repo}")


def stage_grid(
    settings: Settings, data: StepData, base_folder: Path, environment: dict[str, Any]
) -> None:
    """Train the grid (seed 1), keep only the best model so far, export it as seed 1.

    After each run, the selection rule compares it with the best so far: the loser's
    folder is deleted, so at most two models are on disk. Comparing two at a time with the
    same rule picks the same run as comparing all six at the end (the key is a total order).
    """
    mined = read_negatives(settings, data)
    configs = grid_configs()[:1] if settings.smoke else grid_configs()
    runs: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for config in configs:
        model, record = train_and_validate(settings, data, base_folder, mined["negatives"], config)
        folder = settings.work_dir / f"grid-e{config['epochs']}-lr{config['learning_rate']}"
        save_fp16(model, folder)
        del model
        free_gpu()
        runs.append(record)
        write_json(
            settings.output_dir / "grid.json", {"runs": runs, "selected": None, "complete": False}
        )
        if best is None or select_config([best, record]) is record:
            if best is not None:
                shutil.rmtree(
                    settings.work_dir / f"grid-e{best['epochs']}-lr{best['learning_rate']}"
                )
            best = record
        else:
            shutil.rmtree(folder)
    selected = select_config(runs)
    if best is not selected:
        raise RuntimeError("the pairwise pick differs from the pick over all runs")
    chosen = {"epochs": selected["epochs"], "learning_rate": selected["learning_rate"]}
    grid = {"runs": runs, "selected": chosen, "complete": True}
    write_json(settings.output_dir / "grid.json", grid)
    log(f"grid: selected {chosen} (val recall@10 {selected['val_recall_at_10']:.4f})")
    seed_dir = settings.work_dir / f"seed-{GRID_SEED}"
    if seed_dir.exists():
        shutil.rmtree(seed_dir)
    seed_dir.mkdir(parents=True)
    shutil.move(
        str(settings.work_dir / f"grid-e{chosen['epochs']}-lr{chosen['learning_rate']}"),
        str(seed_dir / "model"),
    )
    export_seed(settings, GRID_SEED, selected, shared_context(mined, grid, environment, settings))


def stage_seeds(
    settings: Settings, data: StepData, base_folder: Path, environment: dict[str, Any]
) -> None:
    """Train seeds 2 and 3 with the grid's pick (spread only) and export each."""
    mined = read_negatives(settings, data)
    grid = read_json(settings.output_dir / "grid.json")
    if not grid["complete"]:
        raise SystemExit("grid.json is not complete: run the grid stage first")
    context = shared_context(mined, grid, environment, settings)
    for seed in SPREAD_SEEDS:
        config = {**grid["selected"], "seed": seed}
        model, record = train_and_validate(settings, data, base_folder, mined["negatives"], config)
        save_fp16(model, settings.work_dir / f"seed-{seed}" / "model")
        del model
        free_gpu()
        export_seed(settings, seed, record, context)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse the command line (see the module docstring)."""
    parser = argparse.ArgumentParser(description="Step 6: fine-tune bge-m3 (docs/STEP6.md).")
    parser.add_argument(
        "--stage", required=True, choices=["check", "smoke", "mine", "grid", "seeds", "all"]
    )
    parser.add_argument("--data-dir", type=Path, default=Path("step6/data"))
    parser.add_argument("--output-dir", type=Path, help="small JSON files and the seed zips")
    parser.add_argument(
        "--work-dir", type=Path, default=Path("/tmp/step6-work"), help="model folders"
    )
    parser.add_argument(
        "--mini-batch-size",
        type=int,
        default=MINI_BATCH_SIZE,
        help="memory only (the cached loss is the same); use 4 if 8 runs out of GPU memory",
    )
    parser.add_argument(
        "--hub-repo",
        default=DEFAULT_HUB_REPO,
        help=f"existing private Hub repo id (never created); default {DEFAULT_HUB_REPO}",
    )
    parser.add_argument(
        "--no-hub",
        action="store_true",
        help="train without pushing to the Hub (output zips only); only on purpose",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the chosen stage(s)."""
    pin_gpu_environment()
    args = parse_args(argv)
    data = load_step_data(args.data_dir)
    if args.stage == "check":
        stage_check(data)
        return 0
    if args.output_dir is None:
        raise SystemExit("--output-dir is required for every stage except check")
    smoke = args.stage == "smoke"
    token = os.environ.get("HF_TOKEN")
    problem = hub_token_problem(args.stage, bool(token), args.no_hub)
    if problem:
        raise SystemExit(problem)
    settings = Settings(
        output_dir=args.output_dir / "smoke" if smoke else args.output_dir,
        work_dir=args.work_dir / "smoke" if smoke else args.work_dir,
        mini_batch_size=args.mini_batch_size,
        hub_repo=None if smoke or args.no_hub or not token else args.hub_repo,
        smoke=smoke,
    )
    if smoke:
        data = smoke_data(data)
    if token and not args.no_hub:
        from huggingface_hub import HfApi

        check_private_hub_repo(HfApi(token=token), args.hub_repo)
        log(f"Hub repo {args.hub_repo}: exists and is private; checked before any GPU work")
    elif smoke:
        log("WARNING: no HF_TOKEN in this run: a training stage will refuse to start")
    environment = prepare_gpu()
    gpu, memory, cuda = (environment[k] for k in ("gpu_name", "gpu_memory_gib", "cuda_version"))
    log(f"GPU: {gpu} ({memory} GiB), CUDA {cuda}")
    base_folder = download_base_model()
    if args.stage in ("smoke", "mine", "all"):
        stage_mine(settings, data, base_folder, environment)
    if args.stage in ("smoke", "grid", "all"):
        stage_grid(settings, data, base_folder, environment)
    if args.stage in ("seeds", "all"):
        stage_seeds(settings, data, base_folder, environment)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
