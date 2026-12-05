"""scripts/push_step6_weights.py on made-up zips and a fake Hub (no network, no token)."""

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from scripts import push_step6_weights as push
from scripts.fetch_step6_model import committed_data_hashes, file_sha256


def manifest_for(model_dir: Path, seed: int) -> dict[str, Any]:
    """A manifest of the declared run, in the shape scripts/train_step6.py writes."""
    hashes = committed_data_hashes()
    return {
        "seed": seed,
        "smoke": False,
        "data": {"pairs_sha256": hashes["pairs.jsonl"], "topics_sha256": hashes["topics.jsonl"]},
        "model_files_sha256": {
            p.relative_to(model_dir).as_posix(): file_sha256(p)
            for p in sorted(model_dir.rglob("*"))
            if p.is_file()
        },
    }


def make_output(root: Path, seed: int, smoke: bool = False) -> None:
    """step6-out/ (or step6-out/smoke/) with one seed's zip and manifest copy."""
    model = root / f"build-{seed}-{smoke}" / f"seed-{seed}" / "model"
    model.mkdir(parents=True)
    (model / "model.safetensors").write_bytes(b"weights %d" % seed)
    (model / "config.json").write_text("{}")
    manifest = {**manifest_for(model, seed), "smoke": smoke}
    (model.parent / "manifest.json").write_text(json.dumps(manifest))
    out = root / "step6-out" / ("smoke" if smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out / f"step6-seed-{seed}.zip", "w") as z:
        for p in sorted(model.parent.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(model.parent.parent).as_posix())
    (out / f"step6-seed-{seed}-manifest.json").write_text(json.dumps(manifest))


class FakeHub:
    """A private repo in memory: upload_folder stores files, model_info reports them."""

    def __init__(self, corrupt: bool = False) -> None:
        """corrupt=True makes the Hub keep different bytes than were uploaded."""
        self.files: dict[str, bytes] = {}
        self.corrupt = corrupt
        self.uploads = 0

    def model_info(self, repo_id: str, files_metadata: bool = False) -> Any:
        """private=True and one sibling per stored file (LFS for .safetensors)."""
        siblings = []
        for name, data in sorted(self.files.items()):
            large = name.endswith(".safetensors")
            lfs = {"sha256": hashlib.sha256(data).hexdigest()} if large else None
            header = b"blob %d\0" % len(data)
            blob = None if large else hashlib.sha1(header + data, usedforsecurity=False).hexdigest()
            fields = {"rfilename": name, "size": len(data), "blob_id": blob, "lfs": lfs}
            siblings.append(type("S", (), fields)())
        return type("Info", (), {"private": True, "siblings": siblings})()

    def upload_folder(
        self, repo_id: str, repo_type: str, folder_path: str, path_in_repo: str, commit_message: str
    ) -> None:
        """Store every file of the folder under path_in_repo."""
        self.uploads += 1
        for p in sorted(Path(folder_path).rglob("*")):
            if p.is_file():
                data = p.read_bytes() + (b"!" if self.corrupt else b"")
                self.files[f"{path_in_repo}/{p.relative_to(folder_path).as_posix()}"] = data


def test_a_good_seed_is_uploaded_verified_and_then_skipped(tmp_path: Path) -> None:
    make_output(tmp_path / "in", 1)
    make_output(tmp_path / "in", 1, smoke=True)  # the smoke run's copy must be ignored
    hub = FakeHub()
    result = push.push_one_seed(hub, "o/r", tmp_path / "in", tmp_path / "work", 1)
    assert result.startswith("seed 1: uploaded") and hub.uploads == 1
    assert sorted(hub.files) == [
        "seed-1/manifest.json",
        "seed-1/model/config.json",
        "seed-1/model/model.safetensors",
    ]
    again = push.push_one_seed(hub, "o/r", tmp_path / "in", tmp_path / "work", 1)
    assert "skipped" in again and hub.uploads == 1
    assert not (tmp_path / "work" / "seed-1").exists()  # unpacked copy removed


def test_a_seed_with_a_changed_weight_file_is_never_uploaded(tmp_path: Path) -> None:
    make_output(tmp_path / "in", 2)
    zip_path = tmp_path / "in" / "step6-out" / "step6-seed-2.zip"
    with zipfile.ZipFile(zip_path) as z:
        members = {n: z.read(n) for n in z.namelist()}
    members["seed-2/model/model.safetensors"] = b"tampered"
    with zipfile.ZipFile(zip_path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    hub = FakeHub()
    with pytest.raises(SystemExit, match="NOT uploaded.*hash: model.safetensors"):
        push.push_one_seed(hub, "o/r", tmp_path / "in", tmp_path / "work", 2)
    assert hub.uploads == 0


def test_a_hub_copy_that_differs_after_upload_stops(tmp_path: Path) -> None:
    make_output(tmp_path / "in", 3)
    with pytest.raises(SystemExit, match="does not match"):
        push.push_one_seed(FakeHub(corrupt=True), "o/r", tmp_path / "in", tmp_path / "w", 3)


def test_unpack_refuses_members_outside_the_seed_folder(tmp_path: Path) -> None:
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("seed-1/../escape.txt", "x")
    with pytest.raises(SystemExit, match="unexpected member"):
        push.unpack(bad, 1, tmp_path / "out")


def test_git_blob_sha1_matches_git(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.write_bytes(b"")
    assert (
        push.git_blob_sha1(empty) == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    )  # git's empty blob


def test_the_push_notebook_has_no_outputs_and_runs_the_checked_script() -> None:
    from scripts.train_step6 import DEFAULT_HUB_REPO

    path = Path(__file__).parent.parent / "step6" / "push_step6.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = "".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    assert all(not c.get("outputs") for c in notebook["cells"] if c["cell_type"] == "code")
    assert 're.fullmatch(r"[0-9a-f]{40}", REPO_COMMIT)' in code
    assert f'HUB_REPO = "{DEFAULT_HUB_REPO}"' in code
    assert '"scripts.push_step6_weights"' in code and "print(token" not in code
