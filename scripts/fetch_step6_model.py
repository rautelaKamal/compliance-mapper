"""Download one step-6 seed from the owner's PRIVATE Hugging Face repo and check it.

Run: uv run --no-sync python -m scripts.fetch_step6_model --seed 1   # [--repo <user>/<name>]

The read token comes only from HF_TOKEN in this repo's .env (env_file.read_key: never the
shell, never printed). scripts/train_step6.py uploads each seed as seed-<n>/ holding
model/ and manifest.json. This script downloads one seed's folder, checks that its
manifest is the declared run (that seed, not a smoke run, trained on exactly the
committed step6/data files) and that every model file has the SHA-256 the training run
recorded, then places the model at data/models/step6-seed<n>/ (gitignored) with the
manifest next to it as data/models/step6-seed<n>.manifest.json.

The laptop has little disk: it holds one model at a time. Delete a model folder once its
candidates are cached (docs/STEP6.md); its hashes stay in the manifest and the run log.
"""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from compliance_mapper import config, env_file
from scripts.train_step6 import DEFAULT_HUB_REPO

MODELS_DIR = config.REPO_ROOT / "data" / "models"
DATA_MANIFEST = config.REPO_ROOT / "step6" / "data" / "manifest.json"
DATA_FILES = ("pairs.jsonl", "topics.jsonl")
NEEDED_FREE_GB = 3.0  # about 1.1 GB of fp16 weights, downloaded once and moved, plus room


def model_dir(seed: int) -> Path:
    """Where a seed's model folder goes: data/models/step6-seed<n>/."""
    return MODELS_DIR / f"step6-seed{seed}"


def manifest_path(seed: int) -> Path:
    """Where a seed's training manifest goes, next to its model folder."""
    return MODELS_DIR / f"step6-seed{seed}.manifest.json"


def file_sha256(path: Path) -> str:
    """SHA-256 of one file, read in 1 MB chunks (weights are large)."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_mismatches(folder: Path, expected: dict[str, str]) -> list[str]:
    """The files (relative paths) that are missing, extra or differ from the recorded SHA-256."""
    actual = {
        str(p.relative_to(folder)): file_sha256(p) for p in sorted(folder.rglob("*")) if p.is_file()
    }
    names = sorted(set(actual) | set(expected))
    return [name for name in names if actual.get(name) != expected.get(name)]


def manifest_problems(
    manifest: dict[str, Any], seed: int, data_hashes: dict[str, str]
) -> list[str]:
    """Why a downloaded manifest is not the declared run of this seed (empty list = fine).

    It must be this seed, not a smoke run, and trained on the committed step6/data files
    (their SHA-256 as recorded in step6/data/manifest.json).
    """
    problems = []
    if manifest.get("seed") != seed:
        problems.append(f"manifest is for seed {manifest.get('seed')!r}, not {seed}")
    if manifest.get("smoke") is not False:
        problems.append("manifest is from a smoke run")
    trained_on = manifest.get("data") or {}
    for name, digest in data_hashes.items():
        # scripts/train_step6.data_summary records "pairs_sha256" and "topics_sha256"
        if trained_on.get(f"{name.split('.')[0]}_sha256") != digest:
            problems.append(f"trained on another {name} than the committed one")
    return problems


def committed_data_hashes() -> dict[str, str]:
    """{file name: SHA-256} of the committed training data, from step6/data/manifest.json."""
    files = json.loads(DATA_MANIFEST.read_text(encoding="utf-8"))["files"]
    return {name: str(files[name]["sha256"]) for name in DATA_FILES}


def refuse_unsafe_start(seed: int) -> None:
    """Stop before downloading if the seed is already here or the disk is too full."""
    if model_dir(seed).exists() or manifest_path(seed).exists():
        raise SystemExit(f"{model_dir(seed)} (or its manifest) exists; delete it first on purpose")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(MODELS_DIR).free / 1e9
    if free_gb < NEEDED_FREE_GB:
        raise SystemExit(f"only {free_gb:.1f} GB free; need {NEEDED_FREE_GB} GB")


def download_seed(repo: str, seed: int, into: Path) -> Path:
    """Download seed-<n>/ of the private repo into a folder; return that seed folder.

    The token is passed to huggingface_hub for this call only; it is never printed,
    written or put in the environment.
    """
    from huggingface_hub import snapshot_download

    token = env_file.read_key("HF_TOKEN")
    snapshot_download(
        repo_id=repo,
        repo_type="model",
        allow_patterns=[f"seed-{seed}/*"],
        local_dir=str(into),
        token=token,
    )
    return into / f"seed-{seed}"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """The command-line options (argv=None reads sys.argv)."""
    parser = argparse.ArgumentParser(description="Fetch and check one step-6 seed")
    parser.add_argument(
        "--repo",
        default=DEFAULT_HUB_REPO,
        help=f"the private Hub repo (default {DEFAULT_HUB_REPO})",
    )
    parser.add_argument("--seed", type=int, required=True, choices=(1, 2, 3))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Download, check the manifest and every file hash, then move the model into place."""
    args = parse_args(argv)
    refuse_unsafe_start(args.seed)
    with tempfile.TemporaryDirectory(dir=MODELS_DIR) as tmp:
        seed_dir = download_seed(args.repo, args.seed, Path(tmp))
        manifest = json.loads((seed_dir / "manifest.json").read_text(encoding="utf-8"))
        problems = manifest_problems(manifest, args.seed, committed_data_hashes())
        mismatched = hash_mismatches(seed_dir / "model", manifest["model_files_sha256"])
        if problems or mismatched:
            raise SystemExit(f"STOP, nothing kept: {problems + [f'hash: {m}' for m in mismatched]}")
        shutil.move(str(seed_dir / "model"), str(model_dir(args.seed)))
        shutil.move(str(seed_dir / "manifest.json"), str(manifest_path(args.seed)))
    print(f"seed {args.seed}: model at {model_dir(args.seed)}; all file hashes match the manifest")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
