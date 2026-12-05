"""Tests of scripts/train_step6.py's pure functions, with small fakes.

No model, no network, no torch: tiny topic trees, ranked lists and hand-made unit vectors.
Each test says in a comment what the expected numbers are and why.
"""

import json
import math
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts import train_step6 as t

REPO = Path(__file__).resolve().parents[1]


def pair(
    standard: str, section: str, cre_id: str, gold: list[str], split: str = "train"
) -> dict[str, Any]:
    """One pairs.jsonl row; the anchor text is '<standard> <section>'."""
    return {
        "split": split,
        "standard": standard,
        "section_id": section,
        "anchor": f"{standard} {section}",
        "cre_id": cre_id,
        "gold_cre_ids": gold,
    }


def unit(*values: float) -> np.ndarray:
    """A unit-length float32 vector."""
    vector = np.array(values, dtype=np.float32)
    normalized: np.ndarray = vector / np.linalg.norm(vector)
    return normalized


# --- Pins and imports --------------------------------------------------------------------


def test_base_model_pin_matches_eval_gate() -> None:
    # The copy in train_step6 must be the eval gate's pin, file for file.
    from compliance_mapper import eval_gate

    assert t.BASE_MODEL_ID == eval_gate.MODEL_ID
    assert t.BASE_MODEL_REVISION == eval_gate.MODEL_REVISION
    assert t.BASE_MODEL_FILES == eval_gate.MODEL_FILES
    assert t.MAX_SEQ_LENGTH == eval_gate.MAX_SEQ_LENGTH


def test_importing_the_script_loads_no_heavy_library() -> None:
    # CI has no torch; the notebook imports them only inside the GPU functions.
    code = (
        "import sys, scripts.train_step6\n"
        "heavy = {'torch', 'sentence_transformers', 'datasets', 'transformers', 'accelerate'}\n"
        "print(sorted(heavy & set(sys.modules)))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


def test_recipe_holds_the_declared_settings() -> None:
    recipe = t.recipe(t.MINI_BATCH_SIZE)
    assert (recipe["batch_size"], recipe["mini_batch_size"], recipe["max_seq_length"]) == (
        32,
        8,
        512,
    )
    assert (recipe["loss_scale"], recipe["warmup_ratio"], recipe["lr_scheduler"]) == (
        20.0,
        0.1,
        "linear",
    )
    assert recipe["mixed_precision"] == "fp16"
    assert "No full-text search, no RRF" in recipe["val_metric"]


# --- Files and hashes --------------------------------------------------------------------


def test_sha256_file_and_tree(tmp_path: Path) -> None:
    # sha256("abc") is the well-known test vector ba7816bf...
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_bytes(b"abc")
    (tmp_path / "sub" / "b.txt").write_bytes(b"abc")
    abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert t.sha256_file(tmp_path / "a.txt") == abc
    assert t.sha256_tree(tmp_path) == {"a.txt": abc, "sub/b.txt": abc}


def test_zip_folder_puts_the_folder_name_first(tmp_path: Path) -> None:
    folder = tmp_path / "seed-1"
    (folder / "model").mkdir(parents=True)
    (folder / "manifest.json").write_text("{}")
    (folder / "model" / "w.safetensors").write_bytes(b"\x00\x01")
    t.zip_folder(folder, tmp_path / "out" / "seed-1.zip")
    with zipfile.ZipFile(tmp_path / "out" / "seed-1.zip") as archive:
        assert archive.namelist() == ["seed-1/manifest.json", "seed-1/model/w.safetensors"]


def test_check_data_hashes() -> None:
    manifest = {"files": {"pairs.jsonl": {"sha256": "aa"}, "topics.jsonl": {"sha256": "bb"}}}
    t.check_data_hashes(manifest, {"pairs.jsonl": "aa", "topics.jsonl": "bb"})
    with pytest.raises(ValueError, match="topics.jsonl"):
        t.check_data_hashes(manifest, {"pairs.jsonl": "aa", "topics.jsonl": "cc"})


# --- Data checks -------------------------------------------------------------------------


def test_split_pairs_refuses_an_unknown_split() -> None:
    train, val = t.split_pairs([pair("S", "1", "a", ["a"]), pair("V", "1", "a", ["a"], "val")])
    assert (len(train), len(val)) == (1, 1)
    with pytest.raises(ValueError, match="test"):
        t.split_pairs([pair("S", "1", "a", ["a"], "test")])


def test_check_standards() -> None:
    train, val = [pair("S", "1", "a", ["a"])], [pair("V", "1", "a", ["a"], "val")]
    t.check_standards(train, val, frozenset({"V"}), frozenset({"X"}))
    with pytest.raises(ValueError, match="train pairs from validation"):
        t.check_standards(train + [pair("V", "2", "a", ["a"])], val, frozenset({"V"}), frozenset())
    with pytest.raises(ValueError, match="val pairs come from"):
        t.check_standards(train, val, frozenset({"V", "W"}), frozenset())
    with pytest.raises(ValueError, match="excluded"):
        t.check_standards(train, val, frozenset({"V"}), frozenset({"S"}))


def test_check_topic_sections_refuses_an_excluded_standard() -> None:
    topics = [{"cre_id": "a", "sections": [{"standard": "S", "section_id": "1", "text": "x"}]}]
    t.check_topic_sections(topics, frozenset({"X"}))
    with pytest.raises(ValueError, match="S"):
        t.check_topic_sections(topics, frozenset({"S"}))


def test_val_sections_groups_pairs_per_section() -> None:
    # Section V:1 has two pairs (gold a, b): one entry. V:0 sorts first.
    pairs = [pair("V", "1", "a", ["b", "a"], "val"), pair("V", "1", "b", ["a", "b"], "val")]
    pairs.append(pair("V", "0", "c", ["c"], "val"))
    sections = t.val_sections(pairs)
    assert [s["key"] for s in sections] == ["V:0", "V:1"]
    assert sections[1] == {"key": "V:1", "anchor": "V 1", "gold_cre_ids": ["a", "b"]}
    with pytest.raises(ValueError, match="disagree"):
        t.val_sections([pair("V", "1", "a", ["a"], "val"), pair("V", "1", "b", ["a", "b"], "val")])


def test_check_positive_is_gold() -> None:
    t.check_positive_is_gold([pair("S", "1", "a", ["a", "b"])])
    with pytest.raises(ValueError, match="S:1"):
        t.check_positive_is_gold([pair("S", "1", "c", ["a", "b"])])


# --- Topic tree and hard negatives -------------------------------------------------------

# Tree: R is the root; A and D are children of R; B and C are children of A; E stands alone.
PARENTS = {"R": [], "A": ["R"], "D": ["R"], "B": ["A"], "C": ["A"], "E": []}


def test_related_topics_are_gold_plus_direct_parents_and_children() -> None:
    # gold {A}: its parent R and children B, C count; its sibling D and E do not.
    assert t.related_topics(["A"], PARENTS) == {"A", "R", "B", "C"}
    # gold {B}: only its parent A; the grandparent R and the sibling C do not count.
    assert t.related_topics(["B"], PARENTS) == {"B", "A"}


def test_choose_negative_skips_gold_and_tree_neighbours() -> None:
    # Ranked R, B, D, E with gold {A}: R (parent) and B (child) are skipped -> D at rank 3.
    related = t.related_topics(["A"], PARENTS)
    assert t.choose_negative(["R", "B", "D", "E"], ["A"], related, top_n=50) == ("D", 3, False)


def test_choose_negative_falls_back_to_the_best_non_gold_topic() -> None:
    # Top 2 = R, B (both related): fall back to the best non-gold topic, R at rank 1.
    related = t.related_topics(["A"], PARENTS)
    assert t.choose_negative(["R", "B", "D"], ["A"], related, top_n=2) == ("R", 1, True)
    # A gold topic is never the fallback: A at rank 1 is skipped, B at rank 2 is chosen.
    assert t.choose_negative(["A", "B", "D"], ["A"], related, top_n=2) == ("B", 2, True)
    with pytest.raises(ValueError, match="no negative"):
        t.choose_negative(["A"], ["A"], related, top_n=50)


def test_unique_texts_keeps_first_seen_order() -> None:
    assert t.unique_texts([["b", "a"], ["a", "c"], ["b"]]) == ["b", "a", "c"]


def test_rank_topics_by_cosine_with_ties_by_cre_id() -> None:
    # query (1, 0): x = (1, 0) scores 1; y and z = (0, 1) both score 0 -> tie, y before z.
    matrix = np.stack([unit(0, 1), unit(1, 0), unit(0, 1)])
    assert t.rank_topics(unit(1, 0), ["z", "x", "y"], matrix) == ["x", "y", "z"]


def test_mine_from_vectors_uses_the_anchors_own_corpus() -> None:
    # Standard S's corpus: A, B, D, E. The anchor "S 1" (gold A) points at B (child of A,
    # skipped), then D. Standard T's corpus gives D another text, pointing away from it.
    corpora = {
        "S": {"A": "a", "B": "b", "D": "d", "E": "e"},
        "T": {"A": "a", "B": "b", "D": "d-t", "E": "e"},
    }
    vectors = {
        "S 1": unit(1, 0, 0),
        "T 1": unit(1, 0, 0),
        "a": unit(0, 0, 1),
        "b": unit(1, 0.1, 0),
        "d": unit(1, 0.2, 0),
        "d-t": unit(-1, 0, 0),
        "e": unit(1, 0.3, 0),
    }
    pairs = [pair("S", "1", "A", ["A"]), pair("T", "1", "A", ["A"])]
    records = t.mine_from_vectors(pairs, corpora, vectors, PARENTS, top_n=50)
    # S: ranking B, D, E, A -> B is A's child -> D (rank 2). T: B, E, A, D -> E (rank 2).
    assert [(r["negative_cre_id"], r["negative_rank"], r["fell_back"]) for r in records] == [
        ("D", 2, False),
        ("E", 2, False),
    ]
    assert set(records[0]) == {
        "standard",
        "section_id",
        "cre_id",
        "negative_cre_id",
        "negative_rank",
        "fell_back",
    }


def test_section_recall_from_vectors_by_hand() -> None:
    # Corpus x, y, z. Section 1 (gold x, y) points at x then z: recall@1 = 1/2.
    # Section 2 (gold z) points at y then z: recall@1 = 0. Mean = 0.25.
    corpus = {"x": "tx", "y": "ty", "z": "tz"}
    vectors = {
        "tx": unit(1, 0, 0),
        "ty": unit(0, 1, 0),
        "tz": unit(0, 0, 1),
        "s1": unit(1, 0, 0.5),
        "s2": unit(0, 1, 0.5),
    }
    sections = [
        {"anchor": "s1", "gold_cre_ids": ["x", "y"]},
        {"anchor": "s2", "gold_cre_ids": ["z"]},
    ]
    assert t.section_recall_from_vectors(sections, corpus, vectors, k=1) == pytest.approx(0.25)
    # recall@2: section 1 finds x (1/2), section 2 finds z (1/1): mean = 0.75.
    assert t.section_recall_from_vectors(sections, corpus, vectors, k=2) == pytest.approx(0.75)


def negative(p: dict[str, Any], cre_id: str) -> dict[str, Any]:
    """A mining record for pair p with hard negative cre_id."""
    return {
        "standard": p["standard"],
        "section_id": p["section_id"],
        "cre_id": p["cre_id"],
        "negative_cre_id": cre_id,
        "negative_rank": 1,
        "fell_back": False,
    }


def test_build_triplets_takes_texts_from_the_anchors_standard() -> None:
    corpora = {
        "S": {"a": "a without S", "b": "b without S"},
        "T": {"a": "a without T", "b": "b without T"},
    }
    pairs = [pair("S", "1", "a", ["a"]), pair("T", "1", "b", ["b"])]
    negatives = [negative(pairs[0], "b"), negative(pairs[1], "a")]
    assert t.build_triplets(pairs, negatives, corpora) == {
        "anchor": ["S 1", "T 1"],
        "positive": ["a without S", "b without T"],
        "negative": ["b without S", "a without T"],
    }
    with pytest.raises(ValueError, match="pair order"):
        t.build_triplets(pairs, negatives[::-1], corpora)


# --- The false-negative mask (pure, no torch) --------------------------------------------


def topics(positive: str, negative: str, gold: set[str]) -> t.RowTopics:
    """One row's topic ids."""
    return t.RowTopics(positive=positive, negative=negative, gold=frozenset(gold))


def test_row_topics_reads_positive_negative_and_gold() -> None:
    pairs = [pair("S", "1", "a", ["a", "b"])]
    assert t.row_topics(pairs, [negative(pairs[0], "n")]) == [topics("a", "n", {"a", "b"})]


def test_false_negative_mask_by_hand() -> None:
    # Row 0's section has gold {A, B}. Row 1 (another section) has positive B; row 2 has
    # hard negative A. Columns = positives A, B, C, then hard negatives N0, N1, A.
    # Anchor 0: column 1 (B) and column 5 (row 2's negative A) are its gold -> masked;
    # column 0 (A) is its own positive -> kept. Anchors 1 and 2: nothing is their gold.
    lookup = [topics("A", "N0", {"A", "B"}), topics("B", "N1", {"B"}), topics("C", "A", {"C"})]
    mask = t.false_negative_mask([0, 1, 2], lookup)
    assert mask == [
        [False, True, False, False, False, True],
        [False, False, False, False, False, False],
        [False, False, False, False, False, False],
    ]
    assert t.mask_counts(mask) == (2, 1)


def test_false_negative_mask_uses_dataset_row_numbers_in_batch_order() -> None:
    # The batch holds dataset rows 7 and 3 (in that order): anchor 0 is row 7.
    lookup = (
        [topics("x", "y", {"x"})] * 3 + [topics("B", "N3", {"B"})] + [topics("x", "y", {"x"})] * 3
    )
    lookup += [topics("A", "N7", {"A", "B"})]
    # Columns: positives A (row 7), B (row 3); negatives N7, N3. Row 7's gold has B.
    assert t.false_negative_mask([7, 3], lookup) == [[False, True, False, False], [False] * 4]


def test_two_rows_of_one_section_mask_each_other() -> None:
    # Same section, gold {A, B}: each row's positive is the other's gold.
    lookup = [topics("A", "N0", {"A", "B"}), topics("B", "N1", {"A", "B"})]
    assert t.false_negative_mask([0, 1], lookup) == [
        [False, True, False, False],
        [True, False, False, False],
    ]


def test_own_hard_negative_is_masked_only_if_gold() -> None:
    # Mining never picks a gold negative, but if it happened, it is masked (column 1 = B+0).
    assert t.false_negative_mask([0], [topics("A", "B", {"A", "B"})]) == [[False, True]]
    assert t.false_negative_mask([0], [topics("A", "N", {"A"})]) == [[False, False]]


def test_masking_per_epoch() -> None:
    # 4 batches, 2 per epoch, 5 rows. Epoch 1 holds rows 0-3 (row 4 not trained).
    log = [
        {"rows": [0, 1], "masked": 2, "anchors_masked": 1},
        {"rows": [2, 3], "masked": 0, "anchors_masked": 0},
        {"rows": [4, 0], "masked": 1, "anchors_masked": 1},
        {"rows": [1, 2, 3], "masked": 3, "anchors_masked": 2},
    ]
    assert t.masking_per_epoch(log, steps_per_epoch=2, n_rows=5) == [
        {
            "epoch": 1,
            "batches": 2,
            "rows_trained": 4,
            "rows_not_trained": 1,
            "masked_candidates": 2,
            "anchors_with_masked_candidates": 1,
        },
        {
            "epoch": 2,
            "batches": 2,
            "rows_trained": 5,
            "rows_not_trained": 0,
            "masked_candidates": 4,
            "anchors_with_masked_candidates": 3,
        },
    ]


# --- The masked loss (LOCAL ONLY: needs torch and sentence-transformers; CI skips) -------


def masked_and_plain_losses(lookup: list[t.RowTopics], mini_batch_size: int) -> tuple[Any, Any]:
    """The masked loss and sentence-transformers' plain cached loss, on a stand-in model.

    The losses only check that model[0] is not a StaticEmbedding, so an Identity layer
    does: no model is built or downloaded.
    """
    torch = pytest.importorskip("torch")
    losses = pytest.importorskip("sentence_transformers.sentence_transformer.losses")
    model = torch.nn.Sequential(torch.nn.Identity())
    masked = t.make_masked_loss_class()(
        model, lookup=lookup, scale=20.0, mini_batch_size=mini_batch_size
    )
    plain = losses.CachedMultipleNegativesRankingLoss(
        model, scale=20.0, mini_batch_size=mini_batch_size
    )
    return masked, plain


def test_masked_scores_and_loss_equal_a_hand_computation() -> None:
    torch = pytest.importorskip("torch")
    # Anchors q0 = (1, 0), q1 = (0, 1); positives p0 = (1, 0), p1 = (0, 1); hard negatives
    # n0 = (1, 1), n1 = (-1, 0). Row 0's gold has row 1's positive B, so (0, 1) is masked.
    lookup = [topics("A", "X", {"A", "B"}), topics("B", "Y", {"B"})]
    masked, _ = masked_and_plain_losses(lookup, mini_batch_size=8)
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    docs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]])
    blocked = torch.tensor([[False, True, False, False], [False, False, False, False]])
    # 20 * cosine: q0 -> 20, (masked), 20/sqrt(2), -20; q1 -> 0, 20, 20/sqrt(2), 0.
    r = 20 / math.sqrt(2)
    expected = torch.tensor([[20.0, -math.inf, r, -20.0], [0.0, 20.0, r, 0.0]])
    assert torch.allclose(masked.masked_scores(q, docs, blocked), expected)
    # loss = mean over anchors of logsumexp(scores) - own positive score.
    by_hand = (
        math.log(math.exp(20) + math.exp(r) + math.exp(-20))
        - 20
        + math.log(2 * math.exp(0) + math.exp(20) + math.exp(r))
        - 20
    ) / 2
    reps = [[q], [docs[:2]], [docs[2:]]]
    loss = masked.calculate_loss(reps, torch.tensor([0, 1]))
    # float32: logsumexp is about 20.003 and float32 steps there are about 2e-6, so the
    # comparison is absolute.
    assert loss.item() == pytest.approx(by_hand, abs=1e-5)


def test_masked_loss_equals_the_plain_loss_when_nothing_is_masked() -> None:
    torch = pytest.importorskip("torch")
    # 6 rows with distinct topics: no candidate is anyone's gold, so the mask is empty.
    lookup = [topics(f"p{i}", f"n{i}", {f"p{i}"}) for i in range(6)]
    masked, plain = masked_and_plain_losses(lookup, mini_batch_size=4)
    generator = torch.Generator().manual_seed(0)
    base = [torch.randn(6, 16, generator=generator) for _ in range(3)]

    def leaves() -> list[list[Any]]:
        """The three columns in mini-batches of 4 and 2, as fresh leaf tensors."""
        return [[c[:4].clone().requires_grad_(), c[4:].clone().requires_grad_()] for c in base]

    labels = torch.arange(6)
    masked_reps, plain_reps = leaves(), leaves()
    masked_loss = masked.calculate_loss(masked_reps, labels, with_backward=True)
    plain_loss = plain.calculate_loss(plain_reps, labels, with_backward=True)
    assert torch.allclose(masked_loss, plain_loss, rtol=1e-6, atol=1e-7)
    for masked_column, plain_column in zip(masked_reps, plain_reps, strict=True):
        for a, b in zip(masked_column, plain_column, strict=True):
            assert torch.allclose(a.grad, b.grad, rtol=1e-5, atol=1e-7)
    assert masked.batch_log == [{"rows": [0, 1, 2, 3, 4, 5], "masked": 0, "anchors_masked": 0}]


def test_masking_a_gold_candidate_lowers_that_anchors_loss() -> None:
    torch = pytest.importorskip("torch")
    # Anchor 0 = (1, 0); its positive p0 = (1, 0) scores 20; row 1's positive p1 = (1, 0.1)
    # scores 20 * 0.995 = 19.9 and is row 0's gold, so it is masked for anchor 0 only.
    # Anchor 0's loss drops from about log(1 + e^-0.1 + 1) = 1.07 to log(2) = 0.69, so the
    # mean over 4 anchors drops by about 0.09; nothing else changes.
    lookup = [topics("p0", "n0", {"p0", "p1"})] + [
        topics(f"p{i}", f"n{i}", {f"p{i}"}) for i in (1, 2, 3)
    ]
    masked, plain = masked_and_plain_losses(lookup, mini_batch_size=8)
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    p = torch.tensor([[1.0, 0.0], [1.0, 0.1], [-1.0, 0.0], [0.0, -1.0]])
    n = torch.tensor([[0.0, 1.0], [0.0, -1.0], [1.0, 0.0], [-1.0, 0.0]])
    labels = torch.arange(4)
    difference = plain.calculate_loss([[q], [p], [n]], labels) - masked.calculate_loss(
        [[q], [p], [n]], labels
    )
    assert difference.item() == pytest.approx(
        (math.log(2 + math.exp(20 * (1 / math.sqrt(1.01)) - 20)) - math.log(2)) / 4, abs=1e-4
    )


# --- Grid and selection ------------------------------------------------------------------


def test_grid_configs_are_the_declared_six() -> None:
    assert [(c["epochs"], c["learning_rate"], c["seed"]) for c in t.grid_configs()] == [
        (1, 1e-5, 1),
        (1, 2e-5, 1),
        (2, 1e-5, 1),
        (2, 2e-5, 1),
        (3, 1e-5, 1),
        (3, 2e-5, 1),
    ]


def run(epochs: int, lr: float, recall: float) -> dict[str, Any]:
    """A grid run record with only the fields the selection rule reads."""
    return {"epochs": epochs, "learning_rate": lr, "val_recall_at_10": recall}


def test_select_config_highest_recall_then_fewer_epochs_then_lower_lr() -> None:
    assert t.select_config([run(1, 1e-5, 0.5), run(3, 2e-5, 0.6)]) == run(3, 2e-5, 0.6)
    assert t.select_config([run(3, 1e-5, 0.6), run(2, 2e-5, 0.6)]) == run(2, 2e-5, 0.6)
    assert t.select_config([run(2, 2e-5, 0.6), run(2, 1e-5, 0.6)]) == run(2, 1e-5, 0.6)
    # 0.1 + 0.2 != 0.3 in floats, but the rule rounds, so this is a tie -> fewer epochs.
    assert t.select_config([run(2, 1e-5, 0.1 + 0.2), run(1, 2e-5, 0.3)]) == run(1, 2e-5, 0.3)
    with pytest.raises(ValueError):
        t.select_config([])


def test_smoke_subset_takes_the_longest_positive_texts_in_pair_order() -> None:
    corpora = {"S": {"a": "x" * 5, "b": "x" * 9, "c": "x" * 9}}
    pairs = [pair("S", "1", "a", ["a"]), pair("S", "2", "b", ["b"]), pair("S", "3", "c", ["c"])]
    assert [p["cre_id"] for p in t.smoke_subset(pairs, corpora, 2)] == ["b", "c"]


# --- Environment, manifest, Hub ----------------------------------------------------------


def test_check_pinned_versions() -> None:
    t.check_pinned_versions(dict(t.PINNED_VERSIONS))
    with pytest.raises(ValueError, match="datasets"):
        t.check_pinned_versions({**t.PINNED_VERSIONS, "datasets": None})
    assert t.package_versions(["numpy", "no-such-package-xyz"])["no-such-package-xyz"] is None


def test_gpu_supported() -> None:
    cuda13 = ["sm_75", "sm_80", "sm_86", "sm_90", "compute_90"]
    assert t.gpu_supported((7, 5), cuda13)  # T4
    assert not t.gpu_supported((6, 0), cuda13)  # P100
    assert t.gpu_supported((8, 9), cuda13)  # newer than every listed sm: runs
    assert not t.gpu_supported((7, 5), ["compute_75"])  # no compiled sm at all


def test_build_manifest_roles_and_fields() -> None:
    context = {"recipe": t.recipe(8), "data": {"pairs_sha256": "aa"}, "grid": [], "environment": {}}
    first = t.build_manifest(
        seed=1, run={"x": 1}, context=context, model_files={"m": "h"}, smoke=False
    )
    second = t.build_manifest(
        seed=2, run={"x": 2}, context=context, model_files={"m": "h"}, smoke=False
    )
    assert first["role"].startswith("adoption candidate")
    assert second["role"].startswith("spread only")
    assert first["base_model"] == {"id": "BAAI/bge-m3", "revision": t.BASE_MODEL_REVISION}
    assert (first["saved_dtype"], first["model_files_sha256"], first["data"]) == (
        "float16",
        {"m": "h"},
        {"pairs_sha256": "aa"},
    )


class FakeHub:
    """A stand-in for huggingface_hub.HfApi that records calls."""

    def __init__(self, private: bool) -> None:
        self.private = private
        self.calls: list[str] = []

    def create_repo(self, **kwargs: Any) -> None:
        assert kwargs["private"] is True
        self.calls.append("create")

    def model_info(self, repo_id: str) -> Any:
        self.calls.append("info")
        return type("Info", (), {"private": self.private})()

    def upload_folder(self, **kwargs: Any) -> None:
        self.calls.append(f"upload {kwargs['path_in_repo']}")


def test_push_uploads_to_a_private_repo_only(tmp_path: Path) -> None:
    seed_dir = tmp_path / "seed-1"
    seed_dir.mkdir()
    private = FakeHub(private=True)
    t.push_seed_folder(private, seed_dir, "someone/bge-m3-step6")
    assert private.calls == ["info", "upload seed-1"]  # never "create"
    public = FakeHub(private=False)
    with pytest.raises(ValueError, match="not private"):
        t.push_seed_folder(public, seed_dir, "someone/bge-m3-step6")
    assert public.calls == ["info"]


# --- The notebook ------------------------------------------------------------------------


def test_notebook_has_no_outputs_and_installs_the_pinned_versions() -> None:
    notebook = json.loads((REPO / "step6" / "train_step6.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert code_cells
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in code_cells)
    source = "".join("".join(c["source"]) for c in code_cells)
    for package, version in t.PINNED_VERSIONS.items():
        assert f"{package}=={version}" in source
    assert "scripts.train_step6" in source


class FakeHubApi:
    """Records the Hub calls; reports the repo as private or not."""

    def __init__(self, private: bool | None) -> None:
        """private: what model_info reports (None = unknown)."""
        self.private = private
        self.created: list[tuple[str, bool]] = []

    def create_repo(self, repo_id: str, repo_type: str, private: bool, exist_ok: bool) -> None:
        """Would create a repo: the script must never call it (the token cannot)."""
        self.created.append((repo_id, private))

    def model_info(self, repo_id: str) -> Any:
        """An object with the .private attribute the code reads."""
        return type("Info", (), {"private": self.private})()


def test_check_private_hub_repo_never_creates_and_refuses_unless_private() -> None:
    api = FakeHubApi(private=True)
    t.check_private_hub_repo(api, t.DEFAULT_HUB_REPO)
    assert api.created == []  # the owner's token cannot create repos
    for status in (False, None):
        with pytest.raises(ValueError, match="not private"):
            t.check_private_hub_repo(FakeHubApi(private=status), t.DEFAULT_HUB_REPO)


def test_the_default_hub_repo_is_the_owners_existing_repo() -> None:
    assert t.DEFAULT_HUB_REPO == "kamalsky1/compliance-mapper-bge-m3-ft"
    assert t.parse_args(["--stage", "check"]).hub_repo == t.DEFAULT_HUB_REPO


def test_a_training_stage_needs_a_token_unless_no_hub_is_chosen() -> None:
    for stage in ("mine", "grid", "seeds", "all"):
        assert "no HF_TOKEN" in (t.hub_token_problem(stage, False, False) or "")
        assert t.hub_token_problem(stage, True, False) is None
        assert t.hub_token_problem(stage, False, True) is None  # --no-hub, on purpose
    for stage in ("check", "smoke"):
        assert t.hub_token_problem(stage, False, False) is None
