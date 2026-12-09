"""The live service's embedding model: step 6b's fine-tuned bge-m3 (seed 1), checked first.

Owner decision (2026-12-09, after the final TEST run, docs/TEST-RESULTS.md): the live
service switches to the adopted step 6b, so its queries and its live index are embedded
with the fine-tuned bge-m3 of seed 1, the exact weights the TEST run scored.

The weights are private (the owner's Hugging Face repo) and never in git. They are
downloaded once with the read token HF_TOKEN from this repo's .env, by the reviewed fetch
script, which checks the training manifest and every file's SHA-256 on the way in:

    uv run python -m scripts.fetch_step6_model --seed 1

It puts the model at data/models/step6-seed1/ (gitignored) and the manifest next to it.
The live service never downloads anything itself: at start it checks that this folder
holds exactly those weights (live_model_problems) and stops with the fetch command if not,
so it can never quietly run on other weights or fall back to the base model. The model
itself is loaded later, on the first mapping (live_wiring.LazyEmbedder). Running the
public base model instead is an explicit choice in .env (LIVE_EMBEDDING=base,
compliance_mapper/live_wiring.py), never a fallback.

The CI eval gate stays on base BAAI/bge-m3 (docs/EVAL-GATE.md says why); tests never load
these weights (they pass a fake embedder).
"""

import json
from pathlib import Path

from compliance_mapper import config
from compliance_mapper.embed_topics import file_sha256, require_local_model_dir
from compliance_mapper.embedding import BgeM3Embedder

# The name the fine-tuned rows are stored under in topic_embeddings (scripts.embed_topics
# --model-name), the same as in the scored step 6b runs.
LIVE_MODEL_NAME = "step6-seed1"
# Where scripts.fetch_step6_model --seed 1 puts the model and its training manifest.
LIVE_MODEL_DIR = config.DATA_DIR / "models" / "step6-seed1"
LIVE_MANIFEST = config.DATA_DIR / "models" / "step6-seed1.manifest.json"
# The SHA-256 of seed 1's weights, the exact file the TEST run scored. It must equal
# scripts.cache_candidates.TEST_MODEL_WEIGHTS["step6-seed1"] (a test checks that).
LIVE_WEIGHTS_SHA256 = {
    "model.safetensors": "9e65ee6dd72ddfd0659e36abc20f2cb7d4a3f5e45aa518f37c509c358c675529"
}
# The SHA-256 of seed 1's training manifest file. The manifest lists every file of the
# model folder (weights, config, tokenizer) with its SHA-256, so pinning it pins them all.
# It is byte-identical to the committed step6/runs/kaggle-v1/step6-seed-1-manifest.json
# (a test checks that), so anyone can verify it from git.
LIVE_MANIFEST_SHA256 = "8e30b585ceec1fdad318e76519de128409665029a3a44787444e8e7dafb0a8bc"
FETCH_COMMAND = "uv run python -m scripts.fetch_step6_model --seed 1"
# Without the owner's read token the weights cannot be fetched; the public base model is
# the other choice (LIVE_EMBEDDING in .env, compliance_mapper/live_wiring.py).
BASE_HINT = (
    "without access to the weights, outside Docker, set LIVE_EMBEDDING=base in .env (public model)"
)


def folder_sha256s(folder: Path) -> dict[str, str]:
    """{relative path: SHA-256} of every file in the folder, each file read once."""
    return {
        p.relative_to(folder).as_posix(): file_sha256(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def manifest_mismatches(actual: dict[str, str], expected: dict[str, str]) -> list[str]:
    """The files (relative paths) that are missing, extra or differ from the manifest.

    actual comes from folder_sha256s, expected from the manifest's model_files_sha256.
    """
    names = sorted(set(actual) | set(expected))
    return [name for name in names if actual.get(name) != expected.get(name)]


def read_manifest_files(manifest: Path) -> dict[str, str] | None:
    """The manifest's {file: SHA-256} map, or None if the file is not a usable manifest."""
    try:
        files = json.loads(manifest.read_text(encoding="utf-8"))["model_files_sha256"]
    except (ValueError, KeyError, TypeError):
        return None
    return files if isinstance(files, dict) else None


def live_model_problems(
    folder: Path = LIVE_MODEL_DIR,
    manifest: Path = LIVE_MANIFEST,
    pinned_weights: dict[str, str] = LIVE_WEIGHTS_SHA256,
    pinned_manifest: str = LIVE_MANIFEST_SHA256,
) -> list[str]:
    """Why the folder is not seed 1's exact model (empty list = fine to load).

    The checks, in order: the folder and the manifest exist; the folder is a
    sentence-transformers folder with safetensors weights; the manifest file has the
    pinned SHA-256 and can be read; every file of the folder has the SHA-256 the manifest
    lists, and the weights have the pinned one (one read of each file). Nothing is loaded.
    """
    if not folder.is_dir() or not manifest.is_file():
        return [f"no fine-tuned model at {folder} (or no manifest next to it)"]
    try:
        require_local_model_dir(folder)
    except ValueError as exc:
        return [str(exc)]
    if file_sha256(manifest) != pinned_manifest:
        return [f"{manifest.name} is not seed 1's pinned training manifest"]
    expected = read_manifest_files(manifest)
    if expected is None:
        return [f"{manifest.name} has no usable model_files_sha256"]
    actual = folder_sha256s(folder)
    problems = [
        f"{name} differs from the training manifest"
        for name in manifest_mismatches(actual, expected)
    ]
    for name, digest in pinned_weights.items():
        if actual.get(name) != digest:
            problems.append(f"{name} is not seed 1's pinned weights")
    return problems


def require_live_model(folder: Path = LIVE_MODEL_DIR, manifest: Path = LIVE_MANIFEST) -> Path:
    """Return the model folder if it holds seed 1's exact model; otherwise stop with why.

    The message always ends with how to fix it: the fetch command (it needs the owner's
    read token, HF_TOKEN in .env), or the base model for anyone without that token. The
    fetch script refuses to overwrite, so a wrong folder and manifest are deleted first,
    on purpose.
    """
    problems = live_model_problems(folder, manifest)
    if problems:
        raise SystemExit(
            "live embedding model not usable: "
            + "; ".join(problems)
            + f". To fix: delete {folder} and {manifest} if they exist, then run "
            + f"{FETCH_COMMAND} (needs HF_TOKEN in .env); or, {BASE_HINT}"
        )
    return folder


def load_live_embedder(folder: Path, batch_size: int) -> BgeM3Embedder:
    """Load the fine-tuned model from its checked local folder (nothing is downloaded).

    require_local_model_dir runs again just before loading: sentence-transformers would
    read a missing path as a Hub model id and try to download it.
    """
    require_local_model_dir(folder)
    return BgeM3Embedder(model_name=str(folder), batch_size=batch_size)
