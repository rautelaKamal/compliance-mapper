"""Push already-trained step-6 seeds from Kaggle output zips to the private Hub repo.

Run (by step6/push_step6.ipynb on Kaggle, with the training version's output attached):
  python -m scripts.push_step6_weights --input-dir /kaggle/input --work-dir /tmp/step6-push

Why it exists: on 2026-12-06 Kaggle Version 1 trained all three seeds, but its HF_TOKEN
secret was not read, so no seed was pushed. This uploads the weights it saved, without
retraining. Per seed, nothing is uploaded unless every check passes first:
- the zip (step6-seed-N.zip from scripts/train_step6.py, never the smoke run's) unpacks
  inside its own seed-N/ folder;
- its manifest equals the manifest copy written next to it (step6-seed-N-manifest.json);
- the manifest is the declared run of that seed: not a smoke run, trained on the committed
  step6/data files (scripts.fetch_step6_model.manifest_problems);
- every model file has the SHA-256 the training run recorded (hash_mismatches).
Then the folder goes to the existing private repo (train_step6.push_seed_folder: checks
the repo is private, never creates one) and is checked AFTER the upload against the Hub's
own record of each file: the LFS SHA-256 of large files, the git blob id of small ones.
A seed already on the Hub with exactly these files is skipped. The token is the HF_TOKEN
environment variable the notebook sets from its secret; it is never printed.
"""

import argparse
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from scripts.fetch_step6_model import committed_data_hashes, hash_mismatches, manifest_problems
from scripts.train_step6 import DEFAULT_HUB_REPO, push_seed_folder

SEEDS = (1, 2, 3)
# (path in the repo, size, git blob id, LFS SHA-256 or None) of one file on the Hub
RemoteFile = tuple[str, int | None, str | None, str | None]


def find_seed_files(input_dir: Path, seed: int) -> tuple[Path, Path]:
    """(zip, manifest copy) of one seed under input_dir; the smoke run's copies are ignored.

    Exactly one of each must exist outside any folder named "smoke", else it stops.
    """
    found = []
    for name in (f"step6-seed-{seed}.zip", f"step6-seed-{seed}-manifest.json"):
        paths = [p for p in sorted(input_dir.rglob(name)) if "smoke" not in p.parts]
        if len(paths) != 1:
            raise SystemExit(f"expected one {name} under {input_dir} (smoke ignored), got {paths}")
        found.append(paths[0])
    return found[0], found[1]


def unpack(zip_path: Path, seed: int, work_dir: Path) -> Path:
    """Unzip one seed's zip into work_dir; return work_dir/seed-N. Refuses odd member paths.

    Every member must sit inside seed-N/ (no absolute path, no ".."), as export_seed wrote it.
    """
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            parts = PurePosixPath(name).parts
            if name.startswith("/") or ".." in parts or parts[:1] != (f"seed-{seed}",):
                raise SystemExit(f"{zip_path.name}: unexpected member {name!r}")
        archive.extractall(work_dir)
    return work_dir / f"seed-{seed}"


def git_blob_sha1(path: Path) -> str:
    """The git blob id of a file, as the Hub reports it for files not stored in LFS."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def file_sha256(path: Path) -> str:
    """SHA-256 of one file (the Hub's LFS hash of a large file)."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_check_problems(seed_dir: Path, manifest_copy: dict[str, Any], seed: int) -> list[str]:
    """Why this unpacked seed must not be uploaded (empty list = it may be uploaded)."""
    manifest = json.loads((seed_dir / "manifest.json").read_text(encoding="utf-8"))
    problems = [] if manifest == manifest_copy else ["the zip's manifest differs from its copy"]
    problems += manifest_problems(manifest, seed, committed_data_hashes())
    problems += [
        f"hash: {m}" for m in hash_mismatches(seed_dir / "model", manifest["model_files_sha256"])
    ]
    return problems


def remote_problems(remote: list[RemoteFile], seed_dir: Path, seed: int) -> list[str]:
    """Differences between the local seed-N folder and the Hub's files under seed-N/.

    Every local file must be on the Hub at the same path, with the same LFS SHA-256 (large
    files) or git blob id (small files); no other file may be under seed-N/ on the Hub.
    """
    on_hub = {path: (blob, lfs) for path, _size, blob, lfs in remote}
    local = {
        f"seed-{seed}/{p.relative_to(seed_dir).as_posix()}": p
        for p in sorted(seed_dir.rglob("*"))
        if p.is_file()
    }
    problems = [
        f"extra on the Hub: {path}"
        for path in sorted(on_hub)
        if path.startswith(f"seed-{seed}/") and path not in local
    ]
    for path, file in local.items():
        if path not in on_hub:
            problems.append(f"missing on the Hub: {path}")
            continue
        blob, lfs = on_hub[path]
        expected = file_sha256(file) if lfs is not None else git_blob_sha1(file)
        if (lfs if lfs is not None else blob) != expected:
            problems.append(f"differs on the Hub: {path}")
    return problems


def remote_files(api: Any, repo_id: str) -> list[RemoteFile]:
    """The Hub's record of every file in the repo (path, size, blob id, LFS SHA-256)."""
    files: list[RemoteFile] = []
    for sibling in api.model_info(repo_id, files_metadata=True).siblings or []:
        lfs = sibling.lfs
        lfs_sha = None if lfs is None else getattr(lfs, "sha256", None) or lfs.get("sha256")
        files.append((sibling.rfilename, sibling.size, sibling.blob_id, lfs_sha))
    return files


def push_one_seed(api: Any, repo_id: str, input_dir: Path, work_dir: Path, seed: int) -> str:
    """Check, upload and verify one seed; return a one-line result. Stops on any problem."""
    zip_path, copy_path = find_seed_files(input_dir, seed)
    seed_dir = unpack(zip_path, seed, work_dir)
    try:
        copy = json.loads(copy_path.read_text(encoding="utf-8"))
        problems = local_check_problems(seed_dir, copy, seed)
        if problems:
            raise SystemExit(f"seed {seed}: NOT uploaded: {problems}")
        if not remote_problems(remote_files(api, repo_id), seed_dir, seed):
            return f"seed {seed}: already on the Hub with the same hashes; skipped"
        push_seed_folder(api, seed_dir, repo_id)
        after = remote_problems(remote_files(api, repo_id), seed_dir, seed)
        if after:
            raise SystemExit(f"seed {seed}: uploaded but the Hub copy does not match: {after}")
        return f"seed {seed}: uploaded; every file matches the manifest and the Hub's record"
    finally:
        shutil.rmtree(seed_dir, ignore_errors=True)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """The command-line options (argv=None reads sys.argv)."""
    parser = argparse.ArgumentParser(description="Push trained step-6 seeds to the private Hub")
    parser.add_argument("--input-dir", type=Path, required=True, help="where the zips are")
    parser.add_argument("--work-dir", type=Path, required=True, help="scratch for unzipping")
    parser.add_argument("--hub-repo", default=DEFAULT_HUB_REPO)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Push seeds 1, 2 and 3 one at a time, each checked before and after the upload."""
    args = parse_args(argv)
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("no HF_TOKEN: attach the write-token secret to this notebook")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        print(push_one_seed(api, args.hub_repo, args.input_dir, args.work_dir, seed), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
