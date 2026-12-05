"""Embed every topic once per held-out standard and store it as variant 'exclude:<X>'.

Usage:
  uv run python -m scripts.embed_topics --exclude ASVS [--exclude "NIST 800-53 v5"]
      [--embedder bge-m3|fake]
  uv run python -m scripts.embed_topics --live     # the live service's index (week 3)
  uv run python -m scripts.embed_topics --exclude "NIST 800-53 v5" --exclude "ISO 27001" \
      --exclude CWE --model-path data/models/step6-seed1 --model-name step6-seed1   # step 6

--live builds topic_text.LIVE_VARIANT, which holds every standard's text. It is only for
the live service; no eval reads it.

--model-path / --model-name (step 6): embed with a fine-tuned model from a local
sentence-transformers folder and store its rows under that NAME, next to (never over) the
base model's rows. The topic texts and the leakage rule are exactly the base model's
(embed_variant); only the vectors differ. Eval variants only: not with --live.

The real model needs `uv sync --extra embed`. Batch size comes from EMBED_BATCH_SIZE
(default 16), the base model id from EMBED_MODEL (default BAAI/bge-m3).
Each variant's report is printed and written to results/embed_<variant-slug>.json
(a fine-tuned model's to results/embed_<model-name>_<variant-slug>.json).
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

from compliance_mapper.config import RESULTS_DIR, embed_batch_size, embed_model_name
from compliance_mapper.db import connect
from compliance_mapper.embed_topics import (
    FAKE_MODEL_NAME,
    embed_live_variant,
    embed_variant,
    refuse_reserved_model_name,
    refuse_trained_standards,
    require_local_model_dir,
    weights_sha256s,
    write_report,
)
from compliance_mapper.embedding import BgeM3Embedder, Embedder, FakeEmbedder


def check_fine_tuned_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Stop with a clear message unless --model-path and --model-name are used correctly.

    Both or neither; only with the real embedder and the eval standards' variants (not
    --live, not a standard the model may be trained on, such as ASVS); the name must not
    be the base model's (its rows would be replaced) and the folder must be a local
    sentence-transformers folder with safetensors weights (nothing is downloaded).
    """
    if args.model_path is None and args.model_name is None:
        return
    if args.model_path is None or args.model_name is None:
        parser.error("--model-path and --model-name go together")
    if args.embedder != "bge-m3":
        parser.error("--model-path needs --embedder bge-m3 (a fine-tuned bge-m3 folder)")
    if args.live:
        parser.error("--model-path is for the eval variants only (step 6), not --live")
    try:
        refuse_trained_standards(args.exclude)
        refuse_reserved_model_name(args.model_name, embed_model_name())
        require_local_model_dir(args.model_path)
    except ValueError as exc:
        parser.error(str(exc))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the standards to exclude (repeatable), --live, the embedder, and a fine-tuned model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="STANDARD",
        help="standard name to hold out; repeat for several variants",
    )
    parser.add_argument(
        "--live", action="store_true", help="also build the live service's index (all standards)"
    )
    parser.add_argument("--embedder", choices=["bge-m3", "fake"], default="bge-m3")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="step 6: local sentence-transformers folder of a fine-tuned bge-m3",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="step 6: name the fine-tuned rows are stored under, e.g. step6-seed1",
    )
    args = parser.parse_args(argv)
    if not args.exclude and not args.live:
        parser.error("give at least one --exclude STANDARD, or --live")
    check_fine_tuned_args(parser, args)
    return args


def make_embedder(
    kind: str, batch_size: int, model_path: Path | None = None, model_name: str | None = None
) -> tuple[Embedder, str]:
    """Return (embedder, model name stored in the table) for 'bge-m3' or 'fake'.

    With model_path (step 6) the fine-tuned folder is loaded instead of the base model and
    its rows are stored under model_name. The model is loaded once here and reused for
    every variant (one model at a time).
    """
    if kind == "fake":
        return FakeEmbedder(), FAKE_MODEL_NAME
    if model_path is not None and model_name is not None:
        return BgeM3Embedder(model_name=str(model_path), batch_size=batch_size), model_name
    model_name = embed_model_name()
    return BgeM3Embedder(model_name=model_name, batch_size=batch_size), model_name


def save_report(report: dict[str, Any], model_load_seconds: float, model_tag: str = "") -> None:
    """Add the load time, print the report and write it, right after its variant.

    Written at once, not at the end: if a later variant fails, the reports of the
    variants already stored in the database still match them. model_tag (step 6) keeps a
    fine-tuned model's report from overwriting the base model's.
    """
    report["model_load_seconds"] = model_load_seconds
    path = write_report(report, RESULTS_DIR, model_tag)
    print(json.dumps(report, sort_keys=True, indent=2))
    print(f"wrote {path}")


def fine_tuned_fields(model_path: Path | None) -> dict[str, Any]:
    """Report fields naming the fine-tuned weights: folder name and each file's sha256 (or none).

    Only the folder's name is kept, not its full path, because the report is committed.
    """
    if model_path is None:
        return {}
    return {"model_dir": model_path.name, "weights_sha256": weights_sha256s(model_path)}


def main(argv: list[str] | None = None) -> None:
    """Load the embedder once, then build, embed, store and report each variant."""
    args = parse_args(argv)
    batch_size = embed_batch_size()
    extra = fine_tuned_fields(args.model_path)
    model_tag = args.model_name if args.model_path is not None else ""
    load_start = time.perf_counter()
    embedder, model_name = make_embedder(
        args.embedder, batch_size, args.model_path, args.model_name
    )
    model_load_seconds = round(time.perf_counter() - load_start, 3)
    print(f"embedder {model_name} ready in {model_load_seconds}s (batch size {batch_size})")
    with connect() as conn:
        for standard in args.exclude:
            report = embed_variant(conn, embedder, model_name, standard, batch_size)
            save_report(report | extra, model_load_seconds, model_tag)
        if args.live:
            save_report(
                embed_live_variant(conn, embedder, model_name, batch_size), model_load_seconds
            )


if __name__ == "__main__":
    main()
