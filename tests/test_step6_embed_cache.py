"""Step 6 options of scripts.embed_topics and scripts.cache_candidates (--model-path/-name).

No model weights, no network: the "fine-tuned model" is a folder with a modules.json and a
few bytes named model.safetensors, and BgeM3Embedder is replaced by the fake embedder (or
by a function that fails the test if the model would be loaded). The DB tests use a
throwaway database (tests/conftest.py) and are skipped when no Postgres is reachable.
"""

import hashlib
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from compliance_mapper import config
from compliance_mapper.db import Connection
from compliance_mapper.embed_topics import (
    FINE_TUNED_EVAL_STANDARDS,
    embed_variant,
    file_sha256,
    refuse_reserved_model_name,
    refuse_trained_standards,
    require_local_model_dir,
    weights_sha256s,
    write_report,
)
from compliance_mapper.embedding import FakeEmbedder
from compliance_mapper.eval_cases import EvalCase, build_eval_cases
from compliance_mapper.hybrid import first_line, make_hybrid_search
from compliance_mapper.records import Section, read_jsonl
from compliance_mapper.search import make_db_search
from compliance_mapper.verifier import K
from scripts import cache_candidates, embed_topics, verify_candidates
from scripts.cache_candidates import slug_of, topic_text_differences

BASE = "BAAI/bge-m3"
NAME = "step6-test"
NIST = "NIST 800-53 v5"
WEIGHTS = b"not really weights"


def must_not_load(*args: Any, **kwargs: Any) -> Any:
    """Stands in for the embedding model where a test proves it is never loaded."""
    raise AssertionError("the embedding model was loaded")


def fake_model_dir(tmp_path: Path) -> Path:
    """A folder that passes require_local_model_dir: modules.json + one .safetensors file."""
    folder = tmp_path / "models" / NAME
    folder.mkdir(parents=True)
    (folder / "modules.json").write_text("[]")
    (folder / "model.safetensors").write_bytes(WEIGHTS)
    return folder


@pytest.fixture(autouse=True)
def base_model_is_bge_m3(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test sees the default base model id, whatever the shell's EMBED_MODEL says."""
    monkeypatch.delenv("EMBED_MODEL", raising=False)


# ---- pure helpers -------------------------------------------------------------------


def test_reserved_model_names_are_refused() -> None:
    for name in (BASE, "fake", "", "  "):
        with pytest.raises(ValueError, match="reserved or empty"):
            refuse_reserved_model_name(name, BASE)
    refuse_reserved_model_name("step6-seed1", BASE)


def test_a_model_folder_is_checked_before_loading(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        require_local_model_dir(tmp_path / "typo")  # would otherwise be read as a hub id
    folder = tmp_path / "m"
    folder.mkdir()
    with pytest.raises(ValueError, match="no modules.json"):
        require_local_model_dir(folder)
    (folder / "modules.json").write_text("[]")
    (folder / "pytorch_model.bin").write_bytes(b"pickle")
    with pytest.raises(ValueError, match="no .safetensors"):
        require_local_model_dir(folder)
    (folder / "model.safetensors").write_bytes(WEIGHTS)
    assert require_local_model_dir(folder) == [folder / "model.safetensors"]


def test_weights_hashes_are_plain_file_sha256s(tmp_path: Path) -> None:
    folder = fake_model_dir(tmp_path)
    (folder / "sub").mkdir()
    (folder / "sub" / "extra.safetensors").write_bytes(b"more")
    expected = hashlib.sha256(WEIGHTS).hexdigest()
    assert file_sha256(folder / "model.safetensors") == expected
    assert weights_sha256s(folder) == {
        "model.safetensors": expected,
        "sub/extra.safetensors": hashlib.sha256(b"more").hexdigest(),
    }


def test_only_the_eval_standards_are_indexed_with_a_fine_tuned_model() -> None:
    assert set(FINE_TUNED_EVAL_STANDARDS) == set(cache_candidates.STANDARDS)
    refuse_trained_standards([NIST, "ISO 27001", "CWE"])
    with pytest.raises(ValueError, match="refused: ASVS"):
        refuse_trained_standards(["CWE", "ASVS"])


def test_a_fine_tuned_report_never_overwrites_the_base_report(tmp_path: Path) -> None:
    report = {"variant": "exclude:CWE", "n_texts": 3}
    assert write_report(report, tmp_path).name == "embed_exclude-cwe.json"
    tagged = write_report(report, tmp_path, "step6-seed1")
    assert tagged.name == "embed_step6-seed1_exclude-cwe.json"
    assert json.loads(tagged.read_text()) == report


def test_topic_text_differences() -> None:
    assert topic_text_differences({"a": "x", "b": "y"}, {"b": "y", "a": "x"}) == []
    assert topic_text_differences({"a": "x", "b": "y"}, {"a": "x", "b": "z", "c": "w"}) == [
        "b",
        "c",
    ]


# ---- scripts.embed_topics options ---------------------------------------------------


def test_embed_options_are_checked_before_any_model(tmp_path: Path) -> None:
    folder = str(fake_model_dir(tmp_path))
    bad = [
        ["--exclude", "CWE", "--model-path", folder],
        ["--exclude", "CWE", "--model-name", NAME],
        ["--exclude", "CWE", "--model-path", folder, "--model-name", NAME, "--embedder", "fake"],
        # --live takes only the live service's model (step6-seed1, pinned weights):
        # refused here for the name (tests/test_live_model.py covers the rest).
        ["--live", "--model-path", folder, "--model-name", NAME],
        ["--exclude", "ASVS", "--model-path", folder, "--model-name", NAME],
        ["--exclude", "CWE", "--model-path", folder, "--model-name", BASE],
        ["--exclude", "CWE", "--model-path", str(tmp_path / "missing"), "--model-name", NAME],
    ]
    for argv in bad:
        with pytest.raises(SystemExit):
            embed_topics.parse_args(argv)
    args = embed_topics.parse_args(
        ["--exclude", "CWE", "--model-path", folder, "--model-name", NAME]
    )
    assert args.model_path == Path(folder)
    assert args.model_name == NAME


def recorder(calls: list[dict[str, Any]]) -> Callable[..., FakeEmbedder]:
    """A BgeM3Embedder stand-in that records how it was called and returns the fake one."""

    def make(*args: Any, **kwargs: Any) -> FakeEmbedder:
        calls.append({"args": args, **kwargs})
        return FakeEmbedder()

    return make


def test_embed_loads_the_local_folder_and_names_rows_by_model_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(embed_topics, "BgeM3Embedder", recorder(calls))
    folder = fake_model_dir(tmp_path)
    _, name = embed_topics.make_embedder("bge-m3", 16, folder, NAME)
    assert name == NAME
    assert calls[-1]["model_name"] == str(folder)
    _, name = embed_topics.make_embedder("bge-m3", 16)  # default unchanged
    assert name == BASE
    assert calls[-1]["model_name"] == BASE


# ---- scripts.cache_candidates options -----------------------------------------------


def test_a_fine_tuned_model_on_the_test_half_needs_the_lock_and_its_fixed_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(cache_candidates, "BgeM3Embedder", must_not_load)
    model = ["--model-path", str(fake_model_dir(tmp_path)), "--model-name", NAME]
    with pytest.raises(SystemExit, match="TEST half is locked"):
        cache_candidates.main(["--split", "test", *model])
    with pytest.raises(SystemExit, match="needs --reason"):
        cache_candidates.main(["--split", "test", "--final-test-run", *model])
    unlocked = ["--split", "test", "--final-test-run", "--reason", "r"]
    with pytest.raises(SystemExit):
        cache_candidates.main([*unlocked, *model, "--out-dir", str(tmp_path / "out")])
    assert "--out-dir is refused with --split test" in capsys.readouterr().err
    # cached once only: existing TEST candidates stop the run before the model is loaded
    test_dir = cache_candidates.fine_tuned_dir(NAME, None, "test")
    test_dir.mkdir(parents=True)
    (test_dir / "cwe.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="TEST candidates already cached"):
        cache_candidates.main([*unlocked, *model])
    assert not (tmp_path / "results").exists()  # nothing written, nothing logged
    assert not cache_candidates.fine_tuned_dir(NAME, None, "dev").exists()


def test_cache_options_are_checked_before_any_model(tmp_path: Path) -> None:
    folder = str(fake_model_dir(tmp_path))
    bad = [
        ["--out-dir", str(tmp_path / "out")],  # only for a fine-tuned model
        ["--model-path", folder],
        ["--model-name", NAME],
        ["--model-path", folder, "--model-name", BASE],
        ["--model-path", str(tmp_path / "missing"), "--model-name", NAME],
        [
            "--model-path",
            folder,
            "--model-name",
            NAME,
            "--out-dir",
            str(cache_candidates.CANDIDATE_DIR),
        ],
        [
            "--model-path",
            folder,
            "--model-name",
            NAME,
            "--out-dir",
            str(cache_candidates.TEST_CANDIDATE_DIR),
        ],
    ]
    for argv in bad:
        with pytest.raises(SystemExit):
            cache_candidates.parse_args(argv)


def test_only_the_pinned_seed_with_its_weights_runs_on_the_test_half(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.verify_candidates import STEP6B

    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(cache_candidates, "BgeM3Embedder", must_not_load)
    monkeypatch.setattr(cache_candidates, "connect", must_not_load)  # no TEST case is read
    folder = str(fake_model_dir(tmp_path))
    unlocked = ["--split", "test", "--final-test-run", "--reason", "r", "--model-path", folder]
    with pytest.raises(SystemExit, match="is not the model of a TEST step"):
        cache_candidates.main([*unlocked, "--model-name", NAME])
    # seed 1's name on a folder with other weights (e.g. another seed's folder)
    with pytest.raises(SystemExit, match="is not the pinned weights"):
        cache_candidates.main([*unlocked, "--model-name", "step6-seed1"])
    assert not (tmp_path / "results").exists()  # nothing written, nothing logged
    # the TEST pin is the one step 6b's verifier checks
    assert {STEP6B.embed_model: STEP6B.embed_weights_sha256} == cache_candidates.TEST_MODEL_WEIGHTS


def test_a_fine_tuned_dev_run_never_overwrites_cached_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache_candidates, "BgeM3Embedder", must_not_load)
    monkeypatch.setattr(cache_candidates, "connect", must_not_load)
    out = tmp_path / "out"
    out.mkdir()
    (out / "cwe.jsonl").write_text("{}\n")
    argv = ["--model-path", str(fake_model_dir(tmp_path)), "--model-name", NAME]
    with pytest.raises(SystemExit, match="never overwrites them"):
        cache_candidates.main([*argv, "--out-dir", str(out)])
    assert (out / "cwe.jsonl").read_text() == "{}\n"


def test_fine_tuned_candidates_go_to_their_own_folder(tmp_path: Path) -> None:
    folder = str(fake_model_dir(tmp_path))
    args = cache_candidates.parse_args(["--model-path", folder, "--model-name", "step6-seed1"])
    out = cache_candidates.fine_tuned_dir(args.model_name, args.out_dir)
    assert out == config.PROCESSED_DIR / "candidates" / "step6-seed1"
    assert out != cache_candidates.candidate_dir("dev")
    assert cache_candidates.fine_tuned_dir(NAME, tmp_path / "x") == tmp_path / "x"
    # TEST: its own folder, never the DEV one (the pinned DEV files stay untouched)
    test_out = cache_candidates.fine_tuned_dir("step6-seed1", None, "test")
    assert test_out == config.PROCESSED_DIR / "candidates" / "step6-seed1-test"
    assert test_out not in {out, cache_candidates.candidate_dir("test")}


def test_the_base_model_is_still_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(cache_candidates, "BgeM3Embedder", recorder(calls))
    args = cache_candidates.parse_args([])
    assert (args.model_path, args.model_name, args.out_dir) == (None, None, None)
    cache_candidates.make_embedder(None)
    assert calls[-1]["args"] == (BASE,)


# ---- with a database ----------------------------------------------------------------


def use_db(monkeypatch: pytest.MonkeyPatch, module: Any, conn: Connection) -> None:
    """Make a script's `with connect() as conn:` yield the test database's connection."""

    @contextmanager
    def connect() -> Iterator[Connection]:
        yield conn

    monkeypatch.setattr(module, "connect", connect)


def stored(conn: Connection, variant: str, model: str) -> list[tuple[str, str, str]]:
    """Every stored (cre_id, topic_text, vector text) of one (variant, model), sorted."""
    sql = """
    SELECT cre_id, topic_text, embedding::text FROM topic_embeddings
    WHERE variant = %s AND model = %s ORDER BY cre_id
    """
    return [(str(a), str(b), str(c)) for a, b, c in conn.execute(sql, (variant, model))]


@pytest.mark.db
def test_embed_stores_fine_tuned_rows_beside_the_untouched_base_rows(
    loaded_db: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    embed_variant(loaded_db, FakeEmbedder(), BASE, "CWE", batch_size=2)
    base_before = stored(loaded_db, "exclude:CWE", BASE)
    use_db(monkeypatch, embed_topics, loaded_db)
    monkeypatch.setattr(embed_topics, "BgeM3Embedder", recorder([]))
    monkeypatch.setattr(embed_topics, "RESULTS_DIR", tmp_path / "results")
    folder = fake_model_dir(tmp_path)
    embed_topics.main(
        ["--exclude", "CWE", "--exclude", NIST, "--model-path", str(folder), "--model-name", NAME]
    )
    assert stored(loaded_db, "exclude:CWE", BASE) == base_before  # base rows untouched
    tuned = stored(loaded_db, "exclude:CWE", NAME)
    assert [(c, t) for c, t, _ in tuned] == [(c, t) for c, t, _ in base_before]  # same texts
    assert len(stored(loaded_db, f"exclude:{NIST}", NAME)) == 5
    report = json.loads((tmp_path / "results" / f"embed_{NAME}_exclude-cwe.json").read_text())
    assert report["model"] == NAME
    assert report["model_dir"] == NAME
    assert report["weights_sha256"] == {"model.safetensors": hashlib.sha256(WEIGHTS).hexdigest()}
    assert not (tmp_path / "results" / "embed_exclude-cwe.json").exists()


@pytest.mark.db
def test_search_never_falls_back_to_another_models_rows(loaded_db: Connection) -> None:
    embed_variant(loaded_db, FakeEmbedder(), BASE, "ASVS", batch_size=2)
    embed_variant(loaded_db, FakeEmbedder(), NAME, "CWE", batch_size=2)
    with pytest.raises(ValueError, match="no embeddings for variant 'exclude:ASVS'"):
        make_db_search(loaded_db, FakeEmbedder(), NAME)("admin login", 3, "ASVS")
    hybrid = make_hybrid_search(loaded_db, FakeEmbedder(), NAME, keyword_query=first_line)
    with pytest.raises(ValueError, match="exclude:ASVS"):
        hybrid("admin login", 3, "ASVS")
    assert hybrid("Missing Encryption", 3, "CWE")  # its own variant works


def tiny_cases(
    sections: list[Section], expected_part: str = "dev"
) -> Callable[[str, str], list[EvalCase]]:
    """A split_cases stand-in: every tiny-fixture case of the standard (no split files)."""

    def split_cases(standard: str, part: str) -> list[EvalCase]:
        assert part == expected_part
        return build_eval_cases(sections, standard)

    return split_cases


def prepare_cache(
    db: Connection, sections: list[Section], monkeypatch: pytest.MonkeyPatch, standards: list[str]
) -> None:
    """Point cache_candidates at the test database, the tiny cases and the fake embedder."""
    use_db(monkeypatch, cache_candidates, db)
    monkeypatch.setattr(cache_candidates, "STANDARDS", standards)
    monkeypatch.setattr(cache_candidates, "split_cases", tiny_cases(sections))
    for standard in standards:
        embed_variant(db, FakeEmbedder(), BASE, standard, batch_size=2)


@pytest.mark.db
def test_cache_runs_the_fine_tuned_model_on_dev_and_skips_the_top10_check(
    loaded_db: Connection,
    tiny_sections: list[Section],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    standards = [NIST, "CWE"]
    prepare_cache(loaded_db, tiny_sections, monkeypatch, standards)
    for standard in standards:
        embed_variant(loaded_db, FakeEmbedder(), NAME, standard, batch_size=2)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(cache_candidates, "BgeM3Embedder", recorder(calls))
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")  # no step-1b files here
    folder, out = fake_model_dir(tmp_path), tmp_path / "out"
    argv = ["--model-path", str(folder), "--model-name", NAME, "--out-dir", str(out)]
    assert cache_candidates.main(argv) == 0
    assert calls[0]["args"] == (str(folder),)
    assert "top-10 check skipped: fine-tuned model" in capsys.readouterr().out
    meta = json.loads((out / "meta.json").read_text())
    assert (meta["model"], meta["split"], meta["model_dir"]) == (NAME, "dev", NAME)
    assert meta["top10_check"].startswith("skipped")
    assert meta["weights_sha256"] == {"model.safetensors": hashlib.sha256(WEIGHTS).hexdigest()}
    search = make_hybrid_search(loaded_db, FakeEmbedder(), NAME, 60, 50, keyword_query=first_line)
    rows = read_jsonl(out / "cwe.jsonl")
    assert [r["case_id"] for r in rows] == ["CWE:311"]
    expected = [[c, round(s, 6)] for c, s in search(rows[0]["query_text"], 50, "CWE")]
    assert rows[0]["candidates"] == expected
    assert (out / "nist-800-53-v5.jsonl").exists()
    assert not (tmp_path / "results").exists()


@pytest.mark.db
def test_cache_runs_the_fine_tuned_model_on_test_into_its_folder_and_logs_each_standard(
    loaded_db: Connection,
    tiny_sections: list[Section],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    standards = [NIST, "CWE"]
    prepare_cache(loaded_db, tiny_sections, monkeypatch, standards)
    monkeypatch.setattr(cache_candidates, "split_cases", tiny_cases(tiny_sections, "test"))
    for standard in standards:
        embed_variant(loaded_db, FakeEmbedder(), NAME, standard, batch_size=2)
    monkeypatch.setattr(cache_candidates, "BgeM3Embedder", recorder([]))
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    weights = hashlib.sha256(WEIGHTS).hexdigest()
    monkeypatch.setitem(cache_candidates.TEST_MODEL_WEIGHTS, NAME, weights)  # pinned here
    unlocked = ["--split", "test", "--final-test-run", "--reason", "why"]
    argv = [*unlocked, "--model-path", str(fake_model_dir(tmp_path)), "--model-name", NAME]
    assert cache_candidates.main(argv) == 0
    out = cache_candidates.fine_tuned_dir(NAME, None, "test")
    assert out.name == f"{NAME}-test"
    meta = json.loads((out / "meta.json").read_text())
    assert (meta["model"], meta["split"]) == (NAME, "test")
    assert meta["weights_sha256"] == {"model.safetensors": hashlib.sha256(WEIGHTS).hexdigest()}
    assert [r["case_id"] for r in read_jsonl(out / "cwe.jsonl")] == ["CWE:311"]
    log = (tmp_path / "results" / "test" / "test-runs.log").read_text().splitlines()
    assert len(log) == 2 and all(line.endswith("\treason=why") for line in log)
    assert all(f"cache_candidates {NAME} " in line for line in log)
    assert not cache_candidates.fine_tuned_dir(NAME, None, "dev").exists()
    monkeypatch.setattr(cache_candidates, "BgeM3Embedder", must_not_load)
    with pytest.raises(SystemExit, match="TEST candidates already cached"):
        cache_candidates.main(argv)  # once only
    assert len((tmp_path / "results" / "test" / "test-runs.log").read_text().splitlines()) == 2


@pytest.mark.db
def test_the_verifier_accepts_and_reads_the_test_folder_the_cache_wrote(
    loaded_db: Connection,
    tiny_sections: list[Section],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End to end on the TEST path: cache_candidates writes the folder, then the verifier's
    pinned-input and case-id checks pass on it and build_items reads it (no call)."""
    standards = [NIST, "CWE"]
    prepare_cache(loaded_db, tiny_sections, monkeypatch, standards)
    monkeypatch.setattr(cache_candidates, "split_cases", tiny_cases(tiny_sections, "test"))
    for standard in standards:
        embed_variant(loaded_db, FakeEmbedder(), NAME, standard, batch_size=2)
    monkeypatch.setattr(cache_candidates, "BgeM3Embedder", recorder([]))
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    weights = hashlib.sha256(WEIGHTS).hexdigest()
    monkeypatch.setitem(cache_candidates.TEST_MODEL_WEIGHTS, NAME, weights)
    unlocked = ["--split", "test", "--final-test-run", "--reason", "why"]
    argv = [*unlocked, "--model-path", str(fake_model_dir(tmp_path)), "--model-name", NAME]
    assert cache_candidates.main(argv) == 0
    out = cache_candidates.fine_tuned_dir(NAME, None, "test")

    # Step 6b as declared, but on this test's model, weights and two standards.
    files = tuple((f"{slug_of(s)}.jsonl", "a DEV pin, never a TEST file's hash") for s in standards)
    step = replace(
        verify_candidates.STEP6B,
        candidates=NAME,
        embed_model=NAME,
        embed_weights_sha256=weights,
        candidates_sha256=files,
    )
    assert verify_candidates.candidates_folder(step, "test") == out
    assert verify_candidates.pinned_input_problems(step, out, "test") == []

    def split_case_ids(standard: str, part: str) -> set[str]:
        """The tiny fixture's cases stand in for the TEST split (no split file is read)."""
        assert part == "test"
        return {case.case_id for case in build_eval_cases(tiny_sections, standard)}

    monkeypatch.setattr(verify_candidates, "split_case_ids", split_case_ids)
    for standard in standards:
        rows = read_jsonl(out / f"{slug_of(standard)}.jsonl")
        texts = {c: f"topic {c}" for row in rows for c, _ in row["candidates"]}
        monkeypatch.setattr(verify_candidates, "topic_texts_for", lambda _s, t=texts: t)
        items = verify_candidates.build_items(standard, "groq", "m", step, "test")
        assert [it["row"]["case_id"] for it in items] == [row["case_id"] for row in rows]
        assert items[0]["shown_ids"] == [c for c, _ in rows[0]["candidates"]][:K]
        run_config = verify_candidates.run_config_for(items, standard, "groq", "m", 0, step, "test")
        on_disk = hashlib.sha256((out / f"{slug_of(standard)}.jsonl").read_bytes()).hexdigest()
        assert run_config["candidates_sha256"] == on_disk
        assert (run_config["model"], run_config["embed_weights_sha256"]) == (NAME, weights)
        assert run_config["split"]["part"] == "test"
    # a case the split does not hold stops before any call
    monkeypatch.setattr(verify_candidates, "split_case_ids", lambda _s, _p: {"CWE:other"})
    with pytest.raises(SystemExit, match="STOP before any call"):
        verify_candidates.build_items("CWE", "groq", "m", step, "test")


@pytest.mark.db
def test_cache_stops_before_loading_when_a_variant_is_missing(
    loaded_db: Connection,
    tiny_sections: list[Section],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare_cache(loaded_db, tiny_sections, monkeypatch, [NIST, "CWE"])
    embed_variant(loaded_db, FakeEmbedder(), NAME, "CWE", batch_size=2)  # NIST missing
    monkeypatch.setattr(cache_candidates, "BgeM3Embedder", must_not_load)
    out = tmp_path / "out"
    argv = ["--model-path", str(fake_model_dir(tmp_path)), "--model-name", NAME]
    with pytest.raises(SystemExit, match="no rows for variant 'exclude:NIST 800-53 v5'"):
        cache_candidates.main([*argv, "--out-dir", str(out)])
    assert not out.exists()


@pytest.mark.db
def test_cache_stops_when_the_topic_texts_differ_from_the_base_rows(
    loaded_db: Connection,
    tiny_sections: list[Section],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare_cache(loaded_db, tiny_sections, monkeypatch, ["CWE"])
    embed_variant(loaded_db, FakeEmbedder(), NAME, "CWE", batch_size=2)
    loaded_db.execute(
        "UPDATE topic_embeddings SET topic_text = topic_text || ' changed' "
        "WHERE model = %s AND cre_id = '200-002'",
        (NAME,),
    )
    monkeypatch.setattr(cache_candidates, "BgeM3Embedder", must_not_load)
    argv = ["--model-path", str(fake_model_dir(tmp_path)), "--model-name", NAME]
    with pytest.raises(SystemExit, match=r"differ in 1 topic\(s\) \(e.g. 200-002\)"):
        cache_candidates.main([*argv, "--out-dir", str(tmp_path / "out")])
