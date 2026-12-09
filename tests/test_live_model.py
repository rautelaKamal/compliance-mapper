"""The live service's fine-tuned model check (compliance_mapper/live_model.py).

No real weights: a tiny fake folder stands in for data/models/step6-seed1/, and its
"weights" are a few bytes whose SHA-256 is computed here.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("langgraph.checkpoint.postgres")  # live_wiring needs the llm extra

from compliance_mapper import config, live_model, live_wiring  # noqa: E402
from compliance_mapper.embedding import FakeEmbedder  # noqa: E402
from compliance_mapper.live import live_index_command  # noqa: E402
from scripts import embed_topics  # noqa: E402
from scripts.cache_candidates import TEST_MODEL_WEIGHTS  # noqa: E402
from scripts.fetch_step6_model import manifest_path, model_dir  # noqa: E402

WEIGHTS = b"not really weights"
PIN = {"model.safetensors": hashlib.sha256(WEIGHTS).hexdigest()}
COMMITTED_MANIFEST = (
    config.REPO_ROOT / "step6" / "runs" / "kaggle-v1" / "step6-seed-1-manifest.json"
)


def fake_seed(tmp_path: Path) -> tuple[Path, Path, str]:
    """A model folder, its manifest and the manifest's SHA-256, as the fetch script leaves
    them (fake weights)."""
    folder = tmp_path / "step6-seed1"
    folder.mkdir()
    files = {"modules.json": b"[]", "model.safetensors": WEIGHTS, "tokenizer.json": b"{}"}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    manifest = tmp_path / "step6-seed1.manifest.json"
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    manifest.write_text(json.dumps({"model_files_sha256": hashes}))
    return folder, manifest, hashlib.sha256(manifest.read_bytes()).hexdigest()


# ---- the pins ---------------------------------------------------------------------------


def test_the_weights_pin_is_the_weights_the_test_run_scored() -> None:
    expected = {"model.safetensors": TEST_MODEL_WEIGHTS[live_model.LIVE_MODEL_NAME]}
    assert expected == live_model.LIVE_WEIGHTS_SHA256


def test_the_manifest_pin_is_the_committed_seed_1_manifest() -> None:
    """Anyone can check the pinned manifest against git; it lists the pinned weights."""
    committed = COMMITTED_MANIFEST.read_bytes()
    assert hashlib.sha256(committed).hexdigest() == live_model.LIVE_MANIFEST_SHA256
    files = json.loads(committed)["model_files_sha256"]
    assert files["model.safetensors"] == live_model.LIVE_WEIGHTS_SHA256["model.safetensors"]


def test_the_live_paths_are_where_the_fetch_script_puts_seed_1() -> None:
    assert model_dir(1) == live_model.LIVE_MODEL_DIR
    assert manifest_path(1) == live_model.LIVE_MANIFEST


# ---- the folder check -------------------------------------------------------------------


def test_a_folder_with_the_pinned_weights_and_manifest_passes(tmp_path: Path) -> None:
    folder, manifest, manifest_sha = fake_seed(tmp_path)
    assert live_model.live_model_problems(folder, manifest, PIN, manifest_sha) == []


def test_a_missing_model_stops_the_start_with_the_fetch_command(tmp_path: Path) -> None:
    problems = live_model.live_model_problems(tmp_path / "nope", tmp_path / "nope.json")
    assert problems == [f"no fine-tuned model at {tmp_path / 'nope'} (or no manifest next to it)"]
    with pytest.raises(SystemExit, match="fetch_step6_model --seed 1"):
        live_model.require_live_model(tmp_path / "nope", tmp_path / "nope.json")


def test_every_refusal_says_how_to_fix_it(tmp_path: Path) -> None:
    folder, manifest, _ = fake_seed(tmp_path)  # fake files: not the pinned manifest
    with pytest.raises(SystemExit) as stop:
        live_model.require_live_model(folder, manifest)
    message = str(stop.value)
    assert "not seed 1's pinned training manifest" in message
    assert live_model.FETCH_COMMAND in message
    assert message.endswith(live_model.BASE_HINT)  # the way out without the owner's token


def test_another_manifest_is_refused(tmp_path: Path) -> None:
    folder, manifest, _ = fake_seed(tmp_path)
    problems = live_model.live_model_problems(folder, manifest, PIN, "0" * 64)
    assert problems == ["step6-seed1.manifest.json is not seed 1's pinned training manifest"]


def test_a_malformed_manifest_is_a_problem_not_a_crash(tmp_path: Path) -> None:
    folder, manifest, _ = fake_seed(tmp_path)
    manifest.write_text("not json")
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    problems = live_model.live_model_problems(folder, manifest, PIN, manifest_sha)
    assert problems == ["step6-seed1.manifest.json has no usable model_files_sha256"]


def test_other_weights_are_refused(tmp_path: Path) -> None:
    folder, manifest, manifest_sha = fake_seed(tmp_path)
    other_pin = {"model.safetensors": "0" * 64}
    problems = live_model.live_model_problems(folder, manifest, other_pin, manifest_sha)
    assert problems == ["model.safetensors is not seed 1's pinned weights"]


def test_a_changed_or_extra_file_is_refused(tmp_path: Path) -> None:
    folder, manifest, manifest_sha = fake_seed(tmp_path)
    (folder / "tokenizer.json").write_bytes(b'{"changed": true}')
    (folder / "extra.txt").write_bytes(b"x")
    assert live_model.live_model_problems(folder, manifest, PIN, manifest_sha) == [
        "extra.txt differs from the training manifest",
        "tokenizer.json differs from the training manifest",
    ]


def test_load_live_embedder_loads_the_local_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, _, _ = fake_seed(tmp_path)
    calls: list[dict[str, Any]] = []

    def record(**kwargs: Any) -> FakeEmbedder:
        """Stands in for BgeM3Embedder: records how it was called, loads nothing."""
        calls.append(kwargs)
        return FakeEmbedder()

    monkeypatch.setattr(live_model, "BgeM3Embedder", record)
    live_model.load_live_embedder(folder, 4)
    assert calls == [{"model_name": str(folder), "batch_size": 4}]
    with pytest.raises(ValueError, match="does not exist"):
        live_model.load_live_embedder(tmp_path / "missing", 4)


# ---- the live wiring --------------------------------------------------------------------


def test_the_real_model_is_checked_at_start_and_loaded_only_on_first_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, _, _ = fake_seed(tmp_path)
    loads: list[Path] = []

    def fake_load(path: Path, batch_size: int) -> FakeEmbedder:
        """Stands in for load_live_embedder: records the folder, never loads weights."""
        loads.append(path)
        return FakeEmbedder()

    monkeypatch.setattr(live_model, "require_live_model", lambda: folder)
    monkeypatch.setattr(live_model, "load_live_embedder", fake_load)
    embedder = live_wiring.fine_tuned_embedder()
    assert loads == []  # checked, not loaded
    embedder.embed(["a rule"])
    embedder.embed(["another rule"])
    assert loads == [folder]  # loaded once, from the checked folder


def test_live_wiring_stops_before_any_pool_without_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_model() -> Any:
        """Stands in for require_live_model when the folder is missing."""
        raise SystemExit("live embedding model not usable: no fine-tuned model")

    def no_pool(*args: Any, **kwargs: Any) -> Any:
        """Proves no connection pool is opened."""
        raise AssertionError("a pool was opened")

    monkeypatch.setattr(live_model, "require_live_model", no_model)
    monkeypatch.setattr(live_wiring, "open_pool", no_pool)
    monkeypatch.setattr(live_wiring, "read_env_values", lambda path: {})  # not the real .env
    with pytest.raises(SystemExit, match="not usable"):
        live_wiring.build_live_services(url="postgresql://unused", llms=[], callbacks=[])


def test_embedder_and_model_name_go_together() -> None:
    """A name without its embedder (or the reverse) would mix two models' vectors."""
    with pytest.raises(ValueError, match="together"):
        live_wiring.build_live_services(model_name="BAAI/bge-m3", llms=[], callbacks=[])
    with pytest.raises(ValueError, match="together"):
        live_wiring.build_live_services(embedder=FakeEmbedder(), llms=[], callbacks=[])


def test_a_missing_live_index_names_the_command_for_that_model() -> None:
    assert live_index_command(live_model.LIVE_MODEL_NAME) == (
        "uv run python -m scripts.embed_topics --live "
        "--model-path data/models/step6-seed1 --model-name step6-seed1"
    )
    assert live_index_command("BAAI/bge-m3") == "uv run python -m scripts.embed_topics --live"


# ---- the embedding switch: LIVE_EMBEDDING in .env ---------------------------------------


@pytest.mark.parametrize(
    ("values", "choice"),
    [
        ({}, "finetuned"),  # missing: step 6b stays the default
        ({"LIVE_EMBEDDING": ""}, "finetuned"),
        ({"LIVE_EMBEDDING": "finetuned"}, "finetuned"),
        ({"LIVE_EMBEDDING": "base"}, "base"),
    ],
)
def test_embedding_choice(values: dict[str, str], choice: str) -> None:
    assert live_wiring.embedding_choice(values) == choice


def test_a_misspelt_embedding_choice_stops_instead_of_guessing() -> None:
    with pytest.raises(ValueError, match="'finetuned' or 'base', got 'fine-tuned'"):
        live_wiring.embedding_choice({"LIVE_EMBEDDING": "fine-tuned"})


def write_env(tmp_path: Path, text: str) -> Path:
    """A made-up .env file for one test (never the repo's real one)."""
    env = tmp_path / ".env"
    env.write_text(text)
    return env


def test_the_default_is_the_fine_tuned_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    checked = FakeEmbedder()
    monkeypatch.setattr(live_wiring, "fine_tuned_embedder", lambda: checked)
    embedder, model_name = live_wiring.live_embedding(write_env(tmp_path, "GROQ_API_KEY=x\n"))
    assert (embedder, model_name) == (checked, live_model.LIVE_MODEL_NAME)
    assert "LIVE_EMBEDDING=finetuned -> step6-seed1, step 6b's" in capsys.readouterr().err


def test_base_uses_the_public_model_and_loads_it_only_on_first_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    loads: list[dict[str, Any]] = []

    def fake_load(**kwargs: Any) -> FakeEmbedder:
        """Stands in for BgeM3Embedder: records how it was called, loads nothing."""
        loads.append(kwargs)
        return FakeEmbedder()

    def no_fine_tuned() -> Any:
        """Proves the fine-tuned model is not even checked in base mode."""
        raise AssertionError("the fine-tuned model was checked")

    monkeypatch.delenv("EMBED_MODEL", raising=False)
    monkeypatch.setattr(live_wiring, "fine_tuned_embedder", no_fine_tuned)
    monkeypatch.setattr(live_wiring, "model_in_hf_cache", lambda name: True)
    monkeypatch.setattr(live_wiring, "BgeM3Embedder", fake_load)
    env = write_env(tmp_path, "LIVE_EMBEDDING=base\n")
    embedder, model_name = live_wiring.live_embedding(env)
    assert model_name == "BAAI/bge-m3"  # the name the base live index is stored under
    assert loads == []  # checked, not loaded
    embedder.embed(["a rule"])
    assert len(loads) == 1
    assert loads[0]["model_name"] == "BAAI/bge-m3"
    assert loads[0]["local_files_only"] is True  # the cache only, never the Hub
    err = capsys.readouterr().err
    assert "LIVE_EMBEDDING=base -> BAAI/bge-m3, the public base model" in err
    assert "step 5's configuration (scored on DEV only), not the adopted step 6b" in err


def test_base_not_in_the_cache_stops_with_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EMBED_MODEL", raising=False)
    monkeypatch.setattr(live_wiring, "model_in_hf_cache", lambda name: False)
    with pytest.raises(SystemExit) as stop:
        live_wiring.live_embedding(write_env(tmp_path, "LIVE_EMBEDDING=base\n"))
    message = str(stop.value)
    assert "BAAI/bge-m3 is not in the local Hugging Face cache" in message
    assert "uv run python -m scripts.embed_topics --live)" in message
    assert "In Docker, use LIVE_EMBEDDING=finetuned" in message


def test_base_refuses_another_model_named_in_the_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Base means BAAI/bge-m3: an exported EMBED_MODEL must not quietly swap the model."""
    monkeypatch.setenv("EMBED_MODEL", "someone/other-model")
    monkeypatch.setattr(live_wiring, "model_in_hf_cache", lambda name: True)
    with pytest.raises(SystemExit, match="EMBED_MODEL in the shell says 'someone/other-model'"):
        live_wiring.live_embedding(write_env(tmp_path, "LIVE_EMBEDDING=base\n"))


def test_model_in_hf_cache_only_trusts_a_cached_file(monkeypatch: pytest.MonkeyPatch) -> None:
    hub = pytest.importorskip("huggingface_hub")
    answers: dict[str, Any] = {"cached/model": "/cache/modules.json", "absent/model": None}
    monkeypatch.setattr(hub, "try_to_load_from_cache", lambda repo, name: answers.get(repo))
    assert live_wiring.model_in_hf_cache("cached/model")
    assert not live_wiring.model_in_hf_cache("absent/model")
    answers["absent/model"] = object()  # huggingface_hub's "known not to exist" marker
    assert not live_wiring.model_in_hf_cache("absent/model")


# ---- scripts.embed_topics --live with the fine-tuned model -----------------------------


def test_live_index_needs_the_live_model_name(tmp_path: Path) -> None:
    folder, _, _ = fake_seed(tmp_path)
    problems = embed_topics.live_model_args_problems(folder, "step6-seed2")
    assert problems == ["--live needs --model-name step6-seed1 (the live service reads those rows)"]
    with pytest.raises(SystemExit):
        embed_topics.parse_args(["--live", "--model-path", str(folder), "--model-name", "x"])


def test_live_index_needs_seed_1s_pinned_model(tmp_path: Path) -> None:
    folder, _, _ = fake_seed(tmp_path)  # fake files: not the pinned manifest or weights
    problems = embed_topics.live_model_args_problems(folder, live_model.LIVE_MODEL_NAME)
    assert problems == ["step6-seed1.manifest.json is not seed 1's pinned training manifest"]
    argv = ["--live", "--model-path", str(folder), "--model-name", live_model.LIVE_MODEL_NAME]
    with pytest.raises(SystemExit):
        embed_topics.parse_args(argv)


def test_live_index_with_the_checked_model_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, _, _ = fake_seed(tmp_path)
    seen: list[Path] = []

    def checked(model_path: Path, manifest: Path) -> list[str]:
        """Stands in for live_model_problems: records the manifest it was given, finds none."""
        seen.append(manifest)
        return []

    monkeypatch.setattr(embed_topics, "live_model_problems", checked)
    argv = ["--live", "--model-path", str(folder), "--model-name", live_model.LIVE_MODEL_NAME]
    args = embed_topics.parse_args(argv)
    assert args.live and args.model_path == folder and args.exclude == []
    assert seen == [tmp_path / "step6-seed1.manifest.json"]  # next to the folder
