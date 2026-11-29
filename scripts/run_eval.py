"""Run the eval for one held-out standard and write results/<run_name>.json.

Usage:
    uv run python -m scripts.run_eval --standard "ASVS" --run-name asvs-numpy-fake \
        --backend numpy --embedder fake [--limit N]

--backend numpy  brute-force in-memory search (no database needed)
--backend db     the Postgres search, compliance_mapper.search.make_db_search
--embedder fake  deterministic bag-of-words vectors (no download)
--embedder bge-m3  the real BAAI/bge-m3 model (needs `uv sync --extra embed`)

The result JSON is deterministic. Peak memory is printed to the terminal only, so it does
not make the result file differ between runs.
"""

import argparse
import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from compliance_mapper import config
from compliance_mapper.embedding import BgeM3Embedder, Embedder, FakeEmbedder
from compliance_mapper.eval_cases import build_eval_cases
from compliance_mapper.memory import mps_allocated_mb, peak_rss_mb
from compliance_mapper.numpy_search import make_numpy_search
from compliance_mapper.records import read_sections, read_topics
from compliance_mapper.runner import SearchFn, format_table, run_eval, write_result

K_MAX = 10
FAKE_MODEL_NAME = "fake"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command-line options (argv=None means the real command line)."""
    parser = argparse.ArgumentParser(description="Score search against OpenCRE expert links.")
    parser.add_argument("--standard", required=True, help='held-out standard, e.g. "ASVS"')
    parser.add_argument("--run-name", required=True, help="name of results/<run-name>.json")
    parser.add_argument("--backend", required=True, choices=["numpy", "db"])
    parser.add_argument("--embedder", required=True, choices=["fake", "bge-m3"])
    parser.add_argument("--limit", type=int, default=None, help="only the first N cases")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="folder with topics.jsonl and sections.jsonl (default: data/processed)",
    )
    parser.add_argument(
        "--results-dir", type=Path, default=config.RESULTS_DIR, help="where to write the JSON"
    )
    return parser.parse_args(argv)


def data_paths(data_dir: Path | None) -> tuple[Path, Path]:
    """Return (topics.jsonl, sections.jsonl) paths: the config defaults, or inside data_dir."""
    if data_dir is None:
        return config.TOPICS_JSONL, config.SECTIONS_JSONL
    return data_dir / "topics.jsonl", data_dir / "sections.jsonl"


def model_name_for(embedder_name: str) -> str:
    """Return the model name recorded in the result (and used to pick DB embedding rows)."""
    if embedder_name == "fake":
        return FAKE_MODEL_NAME
    return config.embed_model_name()


def make_embedder(embedder_name: str) -> Embedder:
    """Create the embedder; bge-m3 is only loaded here, when it is really asked for."""
    if embedder_name == "fake":
        return FakeEmbedder()
    return BgeM3Embedder(model_name=config.embed_model_name(), batch_size=config.embed_batch_size())


def load_make_db_search() -> Callable[..., SearchFn]:
    """Return compliance_mapper.search.make_db_search, imported only when --backend db runs.

    TEMPORARY: compliance_mapper/search.py is written on another branch and does not exist
    on this one, so a normal import would break this script. After merging, the lead
    replaces this function with `from compliance_mapper.search import make_db_search`.
    """
    module = importlib.import_module("compliance_mapper.search")
    make_db_search: Callable[..., SearchFn] = module.make_db_search
    return make_db_search


def print_memory() -> None:
    """Print peak memory (RSS, and Apple GPU memory when available) for this run."""
    line = f"peak RSS: {peak_rss_mb():.0f} MB"
    mps = mps_allocated_mb()
    if mps is not None:
        line += f", MPS allocated: {mps:.0f} MB"
    print(line)


def main(argv: list[str] | None = None) -> int:
    """Build cases for the standard, run them through the chosen search, write and print."""
    args = parse_args(argv)
    topics_path, sections_path = data_paths(args.data_dir)
    sections = read_sections(sections_path)
    cases = build_eval_cases(sections, args.standard)
    if args.limit is not None:
        cases = cases[: args.limit]
    if not cases:
        raise SystemExit(f"no eval cases for standard {args.standard!r} in {sections_path}")

    embedder = make_embedder(args.embedder)
    model_name = model_name_for(args.embedder)
    run_config: dict[str, Any] = {"search": args.backend, "model": model_name}
    output_path = args.results_dir / f"{args.run_name}.json"

    if args.backend == "numpy":
        search_fn = make_numpy_search(read_topics(topics_path), sections, embedder)
        result = run_eval(cases, search_fn, args.standard, K_MAX, args.run_name, run_config)
    else:
        import psycopg

        make_db_search = load_make_db_search()
        with psycopg.connect(config.database_url()) as conn:
            search_fn = make_db_search(conn, embedder, model_name)
            result = run_eval(cases, search_fn, args.standard, K_MAX, args.run_name, run_config)

    write_result(result, output_path)
    print(format_table(result), end="")
    print(f"wrote {output_path}")
    print_memory()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
