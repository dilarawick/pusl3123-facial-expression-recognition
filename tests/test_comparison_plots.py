"""
Tests for the Task 2 comparison graphs (src/comparison_plots.py and
scripts/make_comparison_graphs.py).

Run with:  python -m pytest tests/test_comparison_plots.py -q
Uses made-up run results in a temp folder, so no training is needed.
"""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import comparison_plots as cp  # noqa: E402
from src.data import CLASSES  # noqa: E402

spec = importlib.util.spec_from_file_location("make_comparison_graphs", ROOT / "scripts/make_comparison_graphs.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def write_run(metrics_dir: Path, name: str, accuracy: float, with_metrics=True, with_history=True, seed=0):
    rng = np.random.default_rng(seed)
    summary = {
        "run_name": name,
        "best_val_acc": accuracy,
        "best_val_loss": 1.4,
        "best_epoch": 5,
        "train_acc_at_best": accuracy + 0.15,
    }
    (metrics_dir / f"{name}_summary.json").write_text(json.dumps(summary))
    if with_history:
        with open(metrics_dir / f"{name}_history.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "seconds"])
            for e in range(1, 7):
                writer.writerow([e, 1.8 - 0.2 * e, 0.3 + 0.05 * e, 1.7 - 0.05 * e, accuracy - 0.1 + 0.02 * e, 0.001, 1.0])
    if with_metrics:
        matrix = rng.integers(5, 60, (7, 7))
        per_class = {
            c: {"precision": 0.4, "recall": float(rng.uniform(0.2, 0.8)), "f1": 0.4, "support": 100} for c in CLASSES
        }
        metrics = {
            "run_name": name,
            "accuracy": accuracy,
            "macro_precision": accuracy - 0.02,
            "macro_recall": accuracy - 0.04,
            "per_class": per_class,
            "confusion_matrix": matrix.tolist(),
        }
        (metrics_dir / f"{name}_val_metrics.json").write_text(json.dumps(metrics))


@pytest.fixture
def metrics_dir(tmp_path):
    folder = tmp_path / "metrics"
    folder.mkdir()
    write_run(folder, "baseline", 0.50, seed=1)
    write_run(folder, "exp2_data_augmentation", 0.55, seed=2)
    write_run(folder, "exp1a_batch_norm", 0.53, seed=3)
    return folder


def test_load_runs_puts_the_baseline_first_then_sorts(metrics_dir):
    names = [r["name"] for r in cp.load_runs(metrics_dir)]
    assert names == ["baseline", "exp1a_batch_norm", "exp2_data_augmentation"]


def test_load_runs_filters_and_always_keeps_the_baseline(metrics_dir):
    assert [r["name"] for r in cp.load_runs(metrics_dir, only=["exp2"])] == ["baseline", "exp2_data_augmentation"]


def test_final_model_run_is_left_out(metrics_dir):
    write_run(metrics_dir, "final_model", 0.9)
    assert "final_model" not in [r["name"] for r in cp.load_runs(metrics_dir)]


def test_colours_are_fixed_per_run_and_baseline_is_gray(metrics_dir):
    runs = cp.load_runs(metrics_dir)
    colours = cp.assign_colours(runs)
    assert colours["baseline"] == cp.BASELINE_COLOUR
    assert colours["exp1a_batch_norm"] == cp.SERIES[0] and colours["exp2_data_augmentation"] == cp.SERIES[1]
    assert len(set(colours.values())) == len(colours)
    # the colours of the remaining runs do not change when another run is dropped
    only_two = cp.assign_colours([r for r in runs if r["name"] != "exp1a_batch_norm"])
    assert only_two["exp2_data_augmentation"] == cp.SERIES[0]  


def test_more_experiments_than_colours_are_left_out(tmp_path):
    for i in range(cp.MAX_EXPERIMENTS + 2):
        write_run(tmp_path, f"exp{i:02d}_x", 0.5)
    write_run(tmp_path, "baseline", 0.4)
    kept, dropped = cp.limit_runs(cp.load_runs(tmp_path))
    assert len(kept) == cp.MAX_EXPERIMENTS + 1 and kept[0]["name"] == "baseline"
    assert dropped == ["exp08_x", "exp09_x"]


def test_make_all_writes_the_five_figures(metrics_dir, tmp_path):
    saved = cp.make_all(metrics_dir, tmp_path / "figures")
    assert set(saved) == set(cp.FIGURE_FILES)
    for path in saved.values():
        assert path.exists() and path.stat().st_size > 5_000


def test_runs_without_a_metrics_file_do_not_break_the_graphs(metrics_dir, tmp_path):
    write_run(metrics_dir, "exp3_class_weighted_loss", 0.52, with_metrics=False, seed=4)
    saved = cp.make_all(metrics_dir, tmp_path / "figures")
    assert len(saved) == 5


def test_runs_without_history_are_skipped_in_the_curves(metrics_dir, tmp_path):
    write_run(metrics_dir, "exp3_class_weighted_loss", 0.52, with_history=False, seed=4)
    assert "validation_curves" in cp.make_all(metrics_dir, tmp_path / "figures")


def test_confusion_and_recall_figures_are_skipped_when_no_run_has_metrics(tmp_path):
    folder = tmp_path / "m"
    folder.mkdir()
    write_run(folder, "baseline", 0.5, with_metrics=False)
    saved = cp.make_all(folder, tmp_path / "figures")
    assert "confusion_matrices" not in saved and "per_class_recall" not in saved
    assert "metric_comparison" in saved


def test_no_results_gives_a_clear_error(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No \\*_summary.json"):
        cp.make_all(tmp_path / "empty", tmp_path / "figures")


def test_script_runs_end_to_end(metrics_dir, tmp_path, capsys):
    base = tmp_path / "project"
    (base / "results").mkdir(parents=True)
    (metrics_dir).rename(base / "results/metrics")
    script.main(["--base-dir", str(base)])
    assert len(list((base / "results/figures").glob("ablation_*.png"))) == 5
    assert "Saved" in capsys.readouterr().out
