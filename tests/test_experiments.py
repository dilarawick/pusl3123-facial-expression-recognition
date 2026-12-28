"""
Tests for the controlled-comparison setup (Task 2 Req 1): src/experiments.py and
scripts/run_ablation.py.

Run with:  python -m pytest tests/test_experiments.py -q
The training tests use a tiny synthetic dataset in a temp folder.
"""

import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402
from src import experiments as ex  # noqa: E402

spec = importlib.util.spec_from_file_location("run_ablation", ROOT / "scripts/run_ablation.py")
run_ablation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_ablation)

BASE = {
    "seed": 42,
    "data": {"train_dir": "data/raw/train", "val_split": 0.2, "image_size": 48, "batch_size": 16},
    "preprocessing": {"grayscale": True, "resize": 48, "normalize": True, "augmentation": []},
    "model": {"architecture": "baseline_cnn", "in_channels": 1, "num_classes": 7, "batchnorm": False},
    "training": {"epochs": 20, "optimizer": "adam", "learning_rate": 0.001, "loss": "cross_entropy"},
    "output": {"checkpoint": "models/baseline.pth", "results_dir": "results"},
}


def variant(**changes):
    config = copy.deepcopy(BASE)
    for dotted, value in changes.items():
        section, key = dotted.split("__")
        config[section][key] = value
    return config


# ----------------------------- the checker ----------------------------------
def test_flatten_and_diff():
    assert ex.flatten({"a": {"b": 1}, "c": [1, 2]}) == {"a.b": 1, "c": [1, 2]}
    diff = ex.diff_configs(BASE, variant(model__batchnorm=True))
    assert diff == [("model.batchnorm", False, True)]


def test_single_allowed_change_is_accepted():
    result = ex.check_experiment(BASE, variant(model__batchnorm=True))
    assert result["changed"] == ["model.batchnorm"] and result["errors"] == [] and result["notes"] == []


def test_checkpoint_path_is_ignored():
    exp = variant(output__checkpoint="models/ablation/other.pth")
    result = ex.check_experiment(BASE, exp)
    assert result["changed"] == [] and result["errors"] == []
    assert any("identical" in note for note in result["notes"])


@pytest.mark.parametrize(
    "changes",
    [
        {"data__val_split": 0.3},
        {"data__batch_size": 32},
        {"training__epochs": 30},
        {"training__loss": "mse"},
        {"preprocessing__resize": 64},
        {"output__results_dir": "other"},
    ],
)
def test_changing_a_shared_setting_is_an_error(changes):
    assert ex.check_experiment(BASE, variant(**changes))["errors"]


def test_changing_the_seed_is_an_error():
    exp = copy.deepcopy(BASE)
    exp["seed"] = 7
    assert ex.check_experiment(BASE, exp)["errors"]


def test_changes_in_several_sections_get_a_note_not_an_error():
    result = ex.check_experiment(BASE, variant(model__batchnorm=True, training__learning_rate=0.01))
    assert result["errors"] == [] and any("several sections" in n for n in result["notes"])


def test_same_section_changes_are_still_one_experiment():
    result = ex.check_experiment(BASE, variant(training__learning_rate=0.0005, training__optimizer="sgd"))
    assert result["errors"] == [] and result["notes"] == []


def test_every_shipped_ablation_config_is_a_fair_comparison():
    baseline = yaml.safe_load(open(ROOT / "configs/baseline.yaml"))
    experiments = ex.load_experiment_configs(ROOT / "configs/ablation")
    assert len(experiments) >= 5
    for exp in experiments:
        result = ex.check_experiment(baseline, exp["config"])
        assert result["errors"] == [], f"{exp['name']}: {result['errors']}"
        assert result["changed"], f"{exp['name']} changes nothing"


def test_load_experiment_configs_sorts_and_filters(tmp_path):
    for name in ("exp3_b", "exp1_a", "notes", "exp2_c"):
        (tmp_path / f"{name}.yaml").write_text("seed: 1\n")
    assert [e["name"] for e in ex.load_experiment_configs(tmp_path)] == ["exp1_a", "exp2_c", "exp3_b"]
    assert [e["name"] for e in ex.load_experiment_configs(tmp_path, ["exp2", "exp3_b"])] == ["exp2_c", "exp3_b"]


def test_file_sha256_changes_with_content(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("x")
    b.write_text("y")
    assert ex.file_sha256(a) == ex.file_sha256(a) and ex.file_sha256(a) != ex.file_sha256(b)


# ----------------------------- the runner -----------------------------------
def make_images(root: Path, per_class: int):
    rng = np.random.default_rng(0)
    for i, name in enumerate(data.CLASSES):
        folder = root / name
        folder.mkdir(parents=True)
        for k in range(per_class):
            arr = np.clip(20 + 32 * i + rng.normal(0, 4, (48, 48)), 0, 255).astype(np.uint8)
            Image.fromarray(arr, mode="L").save(folder / f"img_{k}.png")


def write_yaml(path: Path, config: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False))


@pytest.fixture
def project(tmp_path):
    make_images(tmp_path / "data/raw/train", 20)
    make_images(tmp_path / "data/raw/test", 3)
    baseline = {
        "seed": 42,
        "data": {
            "train_dir": "data/raw/train", "test_dir": "data/raw/test",
            "processed_dir": "data/processed", "val_split": 0.2,
            "image_size": 48, "batch_size": 16, "num_workers": 0,
        },
        "preprocessing": {"grayscale": True, "resize": 48, "normalize": True, "augmentation": []},
        "model": {"architecture": "baseline_cnn", "in_channels": 1, "num_classes": 7},
        "training": {
            "epochs": 1, "optimizer": "adam", "learning_rate": 0.001, "weight_decay": 0.0,
            "loss": "cross_entropy", "class_weighted": False, "scheduler": None,
        },
        "output": {"checkpoint": "models/baseline.pth", "results_dir": "results"},
    }
    write_yaml(tmp_path / "configs/baseline.yaml", baseline)

    weighted = copy.deepcopy(baseline)
    weighted["training"]["class_weighted"] = True
    weighted["output"]["checkpoint"] = "models/ablation/exp_weighted.pth"
    write_yaml(tmp_path / "configs/ablation/exp_weighted.yaml", weighted)

    broken = copy.deepcopy(baseline)
    broken["model"]["architecture"] = "nonexistent_cnn"
    broken["output"]["checkpoint"] = "models/ablation/exp_broken.pth"
    write_yaml(tmp_path / "configs/ablation/exp_broken.yaml", broken)
    return tmp_path


def run(project, *extra):
    return run_ablation.main(["--base-dir", str(project), *extra])


def test_check_only_reports_changes_and_trains_nothing(project, capsys):
    assert run(project, "--check-only") == 0
    out = capsys.readouterr().out
    assert "exp_weighted" in out and "training.class_weighted: False -> True" in out
    assert not (project / "results").exists() and not (project / "models").exists()


def test_unfair_config_stops_before_training(project, capsys):
    unfair = yaml.safe_load((project / "configs/ablation/exp_weighted.yaml").read_text())
    unfair["data"]["val_split"] = 0.5
    write_yaml(project / "configs/ablation/exp_weighted.yaml", unfair)
    assert run(project) == 1
    assert "Not a fair comparison" in capsys.readouterr().out
    assert not (project / "models").exists()


def test_full_run_shares_one_split_and_records_a_failure(project):
    code = run(project, "--only", "exp_weighted", "exp_broken")
    assert code == 1  # exp_broken fails

    metrics = project / "results/metrics"
    for name in ("baseline", "exp_weighted"):
        assert (metrics / f"{name}_summary.json").exists()
        assert (metrics / f"{name}_val_metrics.json").exists()
        assert (metrics / f"{name}_history.csv").exists()
    assert not (metrics / "exp_broken_summary.json").exists()

    setup = json.loads((metrics / "ablation_setup.json").read_text())
    status = {r["name"]: r["status"] for r in setup["runs"]}
    assert status["baseline"] == "ok" and status["exp_weighted"] == "ok"
    assert status["exp_broken"].startswith("failed")
    assert setup["validation_split_unchanged_during_runs"] is True
    assert setup["validation_split_sha256"] == ex.file_sha256(project / "data/processed/val_split.csv")
    assert setup["num_train"] + setup["num_val"] == 140
    assert setup["shared_settings"]["seed"] == 42

    # every finished run was validated on the same number of images
    for name in ("baseline", "exp_weighted"):
        val = json.loads((metrics / f"{name}_val_metrics.json").read_text())
        assert val["num_samples"] == setup["num_val"]


def test_skip_existing_does_not_retrain(project):
    run(project, "--only", "exp_weighted")
    summary = project / "results/metrics/exp_weighted_summary.json"
    before = summary.stat().st_mtime_ns
    assert run(project, "--only", "exp_weighted", "--skip-existing") == 0
    assert summary.stat().st_mtime_ns == before
    setup = json.loads((project / "results/metrics/ablation_setup.json").read_text())
    assert all(r["status"].startswith("skipped") for r in setup["runs"])


def test_epochs_override_applies_to_every_run(project):
    run(project, "--only", "exp_weighted", "--epochs", "2")
    for name in ("baseline", "exp_weighted"):
        summary = json.loads((project / f"results/metrics/{name}_summary.json").read_text())
        assert summary["epochs_run"] == 2
