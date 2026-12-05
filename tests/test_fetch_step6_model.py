"""The checks of scripts/fetch_step6_model.py, on made-up files (no network, no token)."""

from pathlib import Path

from scripts import fetch_step6_model as fetch

DATA = {"pairs.jsonl": "aaa", "topics.jsonl": "bbb"}


def good_manifest(seed: int = 1) -> dict[str, object]:
    """A manifest in the shape scripts/train_step6.py writes, for the declared run."""
    return {"seed": seed, "smoke": False, "data": {"pairs_sha256": "aaa", "topics_sha256": "bbb"}}


def test_the_declared_run_has_no_problems() -> None:
    assert fetch.manifest_problems(good_manifest(), 1, DATA) == []


def test_wrong_seed_smoke_run_or_other_data_is_refused() -> None:
    assert fetch.manifest_problems(good_manifest(2), 1, DATA) == ["manifest is for seed 2, not 1"]
    smoke = {**good_manifest(), "smoke": True}
    assert fetch.manifest_problems(smoke, 1, DATA) == ["manifest is from a smoke run"]
    other = {**good_manifest(), "data": {"pairs_sha256": "zzz", "topics_sha256": "bbb"}}
    assert fetch.manifest_problems(other, 1, DATA) == [
        "trained on another pairs.jsonl than the committed one"
    ]


def test_hash_mismatches_find_changed_missing_and_extra_files(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "config.json").write_bytes(b"{}")
    expected = {
        "model.safetensors": fetch.file_sha256(tmp_path / "model.safetensors"),
        "sub/config.json": fetch.file_sha256(tmp_path / "sub" / "config.json"),
    }
    assert fetch.hash_mismatches(tmp_path, expected) == []
    (tmp_path / "sub" / "config.json").write_bytes(b"{ }")
    (tmp_path / "extra.txt").write_bytes(b"x")
    assert fetch.hash_mismatches(tmp_path, {**expected, "gone.bin": "0"}) == [
        "extra.txt",
        "gone.bin",
        "sub/config.json",
    ]


def test_the_committed_data_hashes_are_read_from_the_data_manifest() -> None:
    hashes = fetch.committed_data_hashes()
    assert set(hashes) == {"pairs.jsonl", "topics.jsonl"}
    assert all(len(h) == 64 for h in hashes.values())
