"""Tests for the evaluation pipeline (src/evaluate.py)."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data, evaluate  # noqa: E402
from src.model import build_model  # noqa: E402


def _make_config():
    return {
        "seed": 42,
        "data": {
            "train_dir": "data/raw/train",
            "test_dir": "data/raw/test",
            "processed_dir": "data/processed",
            "val_split": 0.2,
            "image_size": 48,
            "batch_size": 8,
            "num_workers": 0,
        },
        "model": {"architecture": "baseline_cnn", "in_channels": 1, "num_classes": 7},
        "output": {"checkpoint": "models/eval_test.pth", "results_dir": "results"},
    }


def _make_fake_repo(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    for split, per_class in [("train", 10), ("test", 3)]:
        for i, name in enumerate(data.CLASSES):
            folder = tmp_path / "data" / "raw" / split / name
            folder.mkdir(parents=True)
            for k in range(per_class):
                arr = np.clip(20 + 32 * i + rng.normal(0, 4, (48, 48)), 0, 255).astype(np.uint8)
                Image.fromarray(arr, mode="L").save(folder / f"img_{k}.png")
    return tmp_path


def test_compute_metrics_perfect_and_imperfect():
    y_true = [0, 1, 2, 3, 4, 5, 6, 0, 1]
    y_pred = [0, 1, 2, 3, 4, 5, 6, 0, 2]

    metrics = evaluate.compute_metrics(y_true, y_pred)
    assert metrics["num_samples"] == 9
    assert abs(metrics["accuracy"] - 8 / 9) < 1e-6
    assert metrics["confusion_matrix"].shape == (7, 7)
    assert metrics["confusion_matrix"][1, 2] == 1
    assert metrics["per_class"]["Angry"]["precision"] == 1.0
    assert metrics["per_class"]["Angry"]["recall"] == 1.0
    assert metrics["per_class"]["Disgust"]["recall"] == 0.5
    assert 0.0 <= metrics["macro_precision"] <= 1.0
    assert 0.0 <= metrics["macro_recall"] <= 1.0


def test_plot_confusion_matrix_and_curves(tmp_path: Path):
    cm = np.eye(7, dtype=int) * 5
    cm_path = tmp_path / "results/figures/cm.png"
    evaluate.plot_confusion_matrix(cm, save_path=cm_path, title="Test CM")
    assert cm_path.is_file() and cm_path.stat().st_size > 0

    history = [
        {"epoch": 1, "train_loss": 1.8, "val_loss": 1.7, "train_acc": 0.25, "val_acc": 0.30},
        {"epoch": 2, "train_loss": 1.4, "val_loss": 1.5, "train_acc": 0.45, "val_acc": 0.42},
        {"epoch": 3, "train_loss": 1.1, "val_loss": 1.3, "train_acc": 0.60, "val_acc": 0.50},
    ]
    curves_path = tmp_path / "results/figures/curves.png"
    evaluate.plot_training_curves(history, save_path=curves_path, title="Test Curves")
    assert curves_path.is_file() and curves_path.stat().st_size > 0

    csv_path = tmp_path / "history.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    curves_from_csv = tmp_path / "results/figures/curves_csv.png"
    evaluate.plot_training_curves(csv_path, save_path=curves_from_csv)
    assert curves_from_csv.is_file() and curves_from_csv.stat().st_size > 0


def test_evaluate_pipeline_saves_metrics_and_confusion_matrix(tmp_path: Path):
    base = _make_fake_repo(tmp_path)
    cfg = _make_config()
    loaders, _ = data.get_dataloaders(cfg, base)
    model = build_model(cfg)

    metrics = evaluate.evaluate(
        model,
        loaders["val"],
        device="cpu",
        criterion=torch.nn.CrossEntropyLoss(),
        run_name="eval_test",
        split="val",
        results_dir=base / "results",
        save_outputs=True,
        verbose=False,
    )

    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["loss"] is not None and metrics["loss"] > 0.0
    assert (base / "results/metrics/eval_test_val_metrics.json").is_file()
    assert (base / "results/metrics/eval_test_val_per_class_metrics.csv").is_file()
    assert (base / "results/figures/eval_test_val_confusion_matrix.png").is_file()

    saved = json.loads((base / "results/metrics/eval_test_val_metrics.json").read_text())
    assert saved["run_name"] == "eval_test"
    assert saved["split"] == "val"
    assert len(saved["per_class"]) == 7
