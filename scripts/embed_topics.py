"""Embed every topic once per held-out standard and store it as variant 'exclude:<X>'.

Usage:
  uv run python -m scripts.embed_topics --exclude ASVS [--exclude "NIST 800-53 v5"]
      [--embedder bge-m3|fake]
  uv run python -m scripts.embed_topics --live     # the live service's index (week 3)

--live builds topic_text.LIVE_VARIANT, which holds every standard's text. It is only for
the live service; no eval reads it.

The real model needs `uv sync --extra embed`. Batch size comes from EMBED_BATCH_SIZE
(default 16), the model id from EMBED_MODEL (default BAAI/bge-m3).
Each variant's report is printed and written to results/embed_<variant-slug>.json.
"""

import argparse
import json
import time
from typing import Any

from compliance_mapper.config import RESULTS_DIR, embed_batch_size, embed_model_name
from compliance_mapper.db import connect
from compliance_mapper.embed_topics import embed_live_variant, embed_variant, write_report
from compliance_mapper.embedding import BgeM3Embedder, Embedder, FakeEmbedder

FAKE_MODEL_NAME = "fake"


def parse_args() -> argparse.Namespace:
    """Read the standards to exclude (repeatable), --live, and which embedder to use."""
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
    args = parser.parse_args()
    if not args.exclude and not args.live:
        parser.error("give at least one --exclude STANDARD, or --live")
    return args


def make_embedder(kind: str, batch_size: int) -> tuple[Embedder, str]:
    """Return (embedder, model name stored in the table) for 'bge-m3' or 'fake'.

    The model is loaded once here and reused for every variant (one model at a time).
    """
    if kind == "fake":
        return FakeEmbedder(), FAKE_MODEL_NAME
    model_name = embed_model_name()
    return BgeM3Embedder(model_name=model_name, batch_size=batch_size), model_name


def save_report(report: dict[str, Any], model_load_seconds: float) -> None:
    """Add the load time, print the report and write it, right after its variant.

    Written at once, not at the end: if a later variant fails, the reports of the
    variants already stored in the database still match them.
    """
    report["model_load_seconds"] = model_load_seconds
    path = write_report(report, RESULTS_DIR)
    print(json.dumps(report, sort_keys=True, indent=2))
    print(f"wrote {path}")


def main() -> None:
    """Load the embedder once, then build, embed, store and report each variant."""
    args = parse_args()
    batch_size = embed_batch_size()
    load_start = time.perf_counter()
    embedder, model_name = make_embedder(args.embedder, batch_size)
    model_load_seconds = round(time.perf_counter() - load_start, 3)
    print(f"embedder {model_name} ready in {model_load_seconds}s (batch size {batch_size})")
    with connect() as conn:
        for standard in args.exclude:
            report = embed_variant(conn, embedder, model_name, standard, batch_size)
            save_report(report, model_load_seconds)
        if args.live:
            save_report(
                embed_live_variant(conn, embedder, model_name, batch_size), model_load_seconds
            )


if __name__ == "__main__":
    main()
