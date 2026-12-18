"""Evaluation (Task 1 baseline metrics, Task 2 comparison, final test run).

Responsibilities:
  1. PyTorch evaluation pipeline (`evaluate` / `predict`) on a DataLoader.
  2. Compute accuracy, per-class precision/recall/F1 (scikit-learn), and
     macro/weighted precision/recall/F1 for predictions vs labels.
  3. Render the confusion matrix (labels in src/data.py CLASSES order) and
     training/validation loss & accuracy curves to results/figures/, and save
     metrics tables (CSV + JSON) to results/metrics/.
  4. Used on the validation set for baseline (Task 1) and every ablation run
     (Task 2), and ONCE on the held-out test set for the final model
     (scripts/evaluate_final.py).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.data import CLASSES, get_dataloaders, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def predict(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: Optional[Union[str, torch.device]] = None,
    criterion: Optional[torch.nn.Module] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
    """Run inference on a DataLoader and return (y_true, y_pred, avg_loss)."""
    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)

    model.eval()
    all_labels = []
    all_preds = []
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            if criterion is not None:
                loss = criterion(logits, labels)
                total_loss += float(loss.item()) * labels.size(0)
            preds = logits.argmax(dim=1)
            all_labels.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            total_samples += labels.size(0)

    if total_samples == 0:
        raise ValueError("Cannot evaluate on an empty DataLoader")

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    avg_loss = (total_loss / total_samples) if criterion is not None else None
    return y_true, y_pred, avg_loss


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str] = CLASSES,
) -> Dict[str, Any]:
    """Compute accuracy, per-class precision/recall/F1, macro/weighted averages, and confusion matrix."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    labels = list(range(len(class_names)))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, zero_division=0
    )
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0
    )
    weighted_prec, weighted_rec, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)

    per_class = {}
    for idx, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
            "support": int(sup[idx]),
        }

    return {
        "accuracy": acc,
        "macro_precision": float(macro_prec),
        "macro_recall": float(macro_rec),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_prec),
        "weighted_recall": float(weighted_rec),
        "weighted_f1": float(weighted_f1),
        "num_samples": int(len(y_true_arr)),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def save_metrics(
    metrics: Dict[str, Any],
    run_name: str,
    metrics_dir: Union[str, Path],
    split: str = "val",
) -> Tuple[Path, Path]:
    """Save summary JSON and per-class CSV metrics tables."""
    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    summary_path = metrics_dir / f"{run_name}_{split}_metrics.json"
    serializable = {
        "run_name": run_name,
        "split": split,
        "num_samples": metrics["num_samples"],
        "accuracy": round(metrics["accuracy"], 6),
        "macro_precision": round(metrics["macro_precision"], 6),
        "macro_recall": round(metrics["macro_recall"], 6),
        "macro_f1": round(metrics["macro_f1"], 6),
        "weighted_precision": round(metrics["weighted_precision"], 6),
        "weighted_recall": round(metrics["weighted_recall"], 6),
        "weighted_f1": round(metrics["weighted_f1"], 6),
        "loss": round(metrics["loss"], 6) if metrics.get("loss") is not None else None,
        "per_class": {
            cls: {
                "precision": round(vals["precision"], 6),
                "recall": round(vals["recall"], 6),
                "f1": round(vals["f1"], 6),
                "support": vals["support"],
            }
            for cls, vals in metrics["per_class"].items()
        },
        "confusion_matrix": np.asarray(metrics["confusion_matrix"]).tolist(),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    csv_path = metrics_dir / f"{run_name}_{split}_per_class_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "precision", "recall", "f1", "support"])
        for cls, vals in metrics["per_class"].items():
            writer.writerow(
                [
                    cls,
                    f"{vals['precision']:.4f}",
                    f"{vals['recall']:.4f}",
                    f"{vals['f1']:.4f}",
                    vals["support"],
                ]
            )
        writer.writerow(
            [
                "macro_avg",
                f"{metrics['macro_precision']:.4f}",
                f"{metrics['macro_recall']:.4f}",
                f"{metrics['macro_f1']:.4f}",
                metrics["num_samples"],
            ]
        )
        writer.writerow(
            [
                "weighted_avg",
                f"{metrics['weighted_precision']:.4f}",
                f"{metrics['weighted_recall']:.4f}",
                f"{metrics['weighted_f1']:.4f}",
                metrics["num_samples"],
            ]
        )

    return summary_path, csv_path


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str] = CLASSES,
    save_path: Optional[Union[str, Path]] = None,
    normalize: bool = False,
    title: Optional[str] = None,
    show: bool = False,
) -> None:
    """Render and optionally save a confusion matrix heatmap using matplotlib."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_arr = np.asarray(cm, dtype=np.float64 if normalize else np.int64)
    if normalize:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        cm_plot = np.divide(cm_arr, np.maximum(row_sums, 1.0))
    else:
        cm_plot = cm_arr

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm_plot, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title=title or ("Normalized Confusion Matrix" if normalize else "Confusion Matrix"),
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm_plot.max() / 2.0 if cm_plot.size else 0.0
    fmt = ".2f" if normalize else "d"
    for i in range(cm_plot.shape[0]):
        for j in range(cm_plot.shape[1]):
            val = cm_plot[i, j]
            ax.text(
                j,
                i,
                format(val, fmt),
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def plot_training_curves(
    history: Union[Sequence[Dict[str, Any]], str, Path],
    save_path: Optional[Union[str, Path]] = None,
    title: Optional[str] = None,
    show: bool = False,
) -> None:
    """Plot training and validation loss and accuracy curves across epochs."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if isinstance(history, (str, Path)):
        rows = []
        with open(history, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.append(
                    {
                        "epoch": int(row["epoch"]),
                        "train_loss": float(row["train_loss"]),
                        "val_loss": float(row["val_loss"]),
                        "train_acc": float(row["train_acc"]),
                        "val_acc": float(row["val_acc"]),
                    }
                )
        history_rows = rows
    else:
        history_rows = list(history)

    if not history_rows:
        raise ValueError("Cannot plot training curves from an empty history")

    epochs = [int(r["epoch"]) for r in history_rows]
    train_loss = [float(r["train_loss"]) for r in history_rows]
    val_loss = [float(r["val_loss"]) for r in history_rows]
    train_acc = [float(r["train_acc"]) for r in history_rows]
    val_acc = [float(r["val_acc"]) for r in history_rows]

    best_idx = int(np.argmax(val_acc))
    best_epoch = epochs[best_idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(epochs, train_loss, marker="o", markersize=3, label="Train Loss")
    ax1.plot(epochs, val_loss, marker="s", markersize=3, label="Validation Loss")
    ax1.axvline(best_epoch, color="gray", linestyle="--", linewidth=1, alpha=0.7, label=f"Best Epoch ({best_epoch})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend()

    ax2.plot(epochs, train_acc, marker="o", markersize=3, label="Train Accuracy")
    ax2.plot(epochs, val_acc, marker="s", markersize=3, label="Validation Accuracy")
    ax2.axvline(best_epoch, color="gray", linestyle="--", linewidth=1, alpha=0.7, label=f"Best Epoch ({best_epoch})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Training & Validation Accuracy")
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend()

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def evaluate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: Optional[Union[str, torch.device]] = None,
    criterion: Optional[torch.nn.Module] = None,
    class_names: Sequence[str] = CLASSES,
    run_name: Optional[str] = None,
    split: str = "val",
    results_dir: Optional[Union[str, Path]] = None,
    save_outputs: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Full PyTorch evaluation pipeline: inference, metrics, confusion matrix, and saved reports."""
    y_true, y_pred, avg_loss = predict(model, loader, device=device, criterion=criterion)
    metrics = compute_metrics(y_true, y_pred, class_names=class_names)
    metrics["loss"] = avg_loss

    if save_outputs and results_dir is not None and run_name is not None:
        res_dir = Path(results_dir)
        save_metrics(metrics, run_name, res_dir / "metrics", split=split)
        cm_path = res_dir / "figures" / f"{run_name}_{split}_confusion_matrix.png"
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            class_names=class_names,
            save_path=cm_path,
            title=f"{run_name} ({split}) Confusion Matrix",
        )

    if verbose:
        loss_str = f" | loss {avg_loss:.4f}" if avg_loss is not None else ""
        print(
            f"[{run_name or 'eval'} | {split}] "
            f"accuracy {metrics['accuracy']:.4f} | "
            f"macro P/R/F1 {metrics['macro_precision']:.4f}/"
            f"{metrics['macro_recall']:.4f}/{metrics['macro_f1']:.4f}"
            f"{loss_str}"
        )

    return metrics


def main(argv: Optional[Sequence[str]] = None) -> None:
    from src.model import build_model
    from src.train import get_device

    parser = argparse.ArgumentParser(description="Evaluate a trained FER2013 CNN checkpoint")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--checkpoint", default=None, help="defaults to config output.checkpoint")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--base-dir", default=str(REPO_ROOT))
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args(argv)

    base = Path(args.base_dir)
    config = load_config(base / args.config)
    out_cfg = config.get("output") or {}
    checkpoint_rel = args.checkpoint or out_cfg.get("checkpoint", "models/baseline.pth")
    checkpoint_path = base / checkpoint_rel
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    run_name = args.run_name or checkpoint_path.stem
    results_dir = base / out_cfg.get("results_dir", "results")
    device = get_device()

    loaders, _ = get_dataloaders(config, base)
    model = build_model(config).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    evaluate(
        model,
        loaders[args.split],
        device=device,
        criterion=torch.nn.CrossEntropyLoss(),
        run_name=run_name,
        split=args.split,
        results_dir=results_dir,
        save_outputs=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()
