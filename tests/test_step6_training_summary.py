"""docs/STEP6-TRAINING.md's generator, on the committed Kaggle manifests (no network)."""

from compliance_mapper import config
from scripts import step6_training_summary as summary
from scripts.train_step6 import select_config


def test_the_summary_marks_exactly_the_run_the_declared_rule_picks() -> None:
    manifests = summary.read_manifests(config.REPO_ROOT / "step6" / "runs" / "kaggle-v1")
    first = manifests[1]
    picked = select_config(first["grid"])  # the declared rule, recomputed
    assert (picked["epochs"], picked["learning_rate"]) == (
        first["selected_config"]["epochs"],
        first["selected_config"]["learning_rate"],
    )
    grid = summary.grid_lines(first)[2:]
    assert sum(line.endswith("| yes |") for line in grid) == 1
    assert all(m["smoke"] is False for m in manifests.values())
    assert [m["seed"] for m in manifests.values()] == [1, 2, 3]
    text = summary.report(manifests, "kaggle-v1")
    assert "not a DEV number" in text and "adoption candidate" in text
