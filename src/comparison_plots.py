"""
Comparison graphs for the Task 2 ablation study

Reads what every run already saved in results/metrics/ and draws five figures
into results/figures/, so the graphs can be rebuilt without retraining:

    ablation_metric_comparison.png     validation accuracy, macro precision, macro recall
    ablation_validation_curves.png     validation accuracy and loss per epoch
    ablation_overfitting_gap.png       train minus validation accuracy at the best epoch
    ablation_confusion_matrices.png    one confusion matrix per run (rows in %)
    ablation_per_class_recall.png      recall of each emotion for every run

Files read for each run <name>:
    <name>_summary.json       from src/train.py   (required)
    <name>_history.csv        from src/train.py   (curves)
    <name>_val_metrics.json   from src/evaluate.py (precision, recall, confusion matrix)

Colours: the baseline is always gray; every experiment keeps one fixed colour.

Usage:  python scripts/make_comparison_graphs.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.data import CLASSES  # noqa: E402

# Categorical colours in fixed order (light surface). The baseline is gray.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BASELINE_COLOUR = "#6b6b6b"
TEXT, TEXT_MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue_seq", ["#f3f8fe", "#257de0", "#0d3b78"])
MAX_EXPERIMENTS = len(SERIES)

FIGURE_FILES = {
    "metric_comparison": "ablation_metric_comparison.png",
    "validation_curves": "ablation_validation_curves.png",
    "overfitting_gap": "ablation_overfitting_gap.png",
    "confusion_matrices": "ablation_confusion_matrices.png",
    "per_class_recall": "ablation_per_class_recall.png",
}


# Loading runs
def _read_history(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items() if v not in (None, "")})
    return rows


def _read_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_runs(metrics_dir, only: Optional[Sequence[str]] = None, exclude: Sequence[str] = ("final_model",)):
    metrics_dir = Path(metrics_dir)
    runs = []
    for path in sorted(metrics_dir.glob("*_summary.json")):
        name = path.name[: -len("_summary.json")]
        if name in exclude:
            continue
        if only and name != "baseline" and not any(name == o or name.startswith(o) for o in only):
            continue
        runs.append(
            {
                "name": name,
                "summary": _read_json(path),
                "history": _read_history(metrics_dir / f"{name}_history.csv"),
                "metrics": _read_json(metrics_dir / f"{name}_val_metrics.json"),
            }
        )
    runs.sort(key=lambda r: (r["name"] != "baseline", r["name"]))
    return runs


def limit_runs(runs: list, max_experiments: int = MAX_EXPERIMENTS):
    baseline = [r for r in runs if r["name"] == "baseline"]
    experiments = [r for r in runs if r["name"] != "baseline"]
    return baseline + experiments[:max_experiments], [r["name"] for r in experiments[max_experiments:]]


def assign_colours(runs: list) -> Dict[str, str]:
    colours, slot = {}, 0
    for run in runs:
        if run["name"] == "baseline":
            colours[run["name"]] = BASELINE_COLOUR
        else:
            colours[run["name"]] = SERIES[slot % len(SERIES)]
            slot += 1
    return colours


def pretty(name: str) -> str:
    return name.replace("_", " ")


def _accuracy(run) -> float:
    if run["metrics"] is not None:
        return run["metrics"]["accuracy"]
    return run["summary"]["best_val_acc"]


# Drawing helpers
def _style(ax, grid_axis="y"):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT_MUTED)
    ax.yaxis.label.set_color(TEXT_MUTED)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


def _hbars(ax, runs, colours, values, fmt):
    ys = np.arange(len(runs))[::-1]
    for y, run, value in zip(ys, runs, values):
        if value is None or np.isnan(value):
            ax.text(0, y, "n/a", va="center", ha="left", fontsize=8, color=TEXT_MUTED)
            continue
        ax.barh(y, value, height=0.6, color=colours[run["name"]])
        ax.text(value, y, " " + fmt(value) + " " if value >= 0 else " " + fmt(value) + " ", va="center",
                ha="left" if value >= 0 else "right", fontsize=8, color=TEXT, zorder=5,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1))
    ax.set_yticks(ys)
    ax.set_yticklabels([pretty(r["name"]) for r in runs], color=TEXT, fontsize=9)


# Figures
def plot_metric_comparison(runs, path):
    colours = assign_colours(runs)
    panels = [
        ("Accuracy", [_accuracy(r) for r in runs]),
        ("Macro precision", [r["metrics"]["macro_precision"] if r["metrics"] else np.nan for r in runs]),
        ("Macro recall", [r["metrics"]["macro_recall"] if r["metrics"] else np.nan for r in runs]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.55 * len(runs) + 1.8), sharey=True)
    for ax, (title, values) in zip(axes, panels):
        _hbars(ax, runs, colours, values, lambda v: f"{v:.1%}")
        valid = [v for v in values if not np.isnan(v)]
        ax.set_xlim(0, (max(valid) if valid else 1) * 1.22)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        base_value = values[0] if runs and runs[0]["name"] == "baseline" else np.nan
        if not np.isnan(base_value):
            ax.axvline(base_value, color=BASELINE_COLOUR, linestyle="--", linewidth=1)
        ax.set_title(title, fontsize=10, loc="left")
        _style(ax, grid_axis="x")
    fig.suptitle("Validation results by experiment (dashed line = baseline)", fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, path)


def plot_validation_curves(runs, path):
    colours = assign_colours(runs)
    drawn = [r for r in runs if r["history"]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, key, title in ((axes[0], "val_acc", "Validation accuracy"), (axes[1], "val_loss", "Validation loss")):
        for run in drawn:
            epochs = [row["epoch"] for row in run["history"]]
            values = [row[key] for row in run["history"]]
            is_base = run["name"] == "baseline"
            ax.plot(
                epochs, values, color=colours[run["name"]], linewidth=2.4 if is_base else 2,
                linestyle="--" if is_base else "-", label=pretty(run["name"]),
            )
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        _style(ax)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), frameon=False, fontsize=9, labelcolor=TEXT)
    fig.suptitle("Validation curves for every run (dashed gray = baseline)", fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    return _save(fig, path)


def plot_overfitting_gap(runs, path):
    colours = assign_colours(runs)
    gaps = [r["summary"]["train_acc_at_best"] - r["summary"]["best_val_acc"] for r in runs]
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(runs) + 1.6))
    _hbars(ax, runs, colours, gaps, lambda v: f"{100 * v:.1f} points")
    low, high = min(gaps + [0.0]), max(gaps + [0.01])
    ax.set_xlim(low * 1.4 if low < 0 else 0, high * 1.3)
    ax.axvline(0, color=TEXT_MUTED, linewidth=0.8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("Train minus validation accuracy at the best epoch (smaller = less overfitting)", fontsize=10, loc="left")
    _style(ax, grid_axis="x")
    fig.tight_layout()
    return _save(fig, path)


def plot_confusion_matrices(runs, path):
    drawn = [r for r in runs if r["metrics"] is not None]
    if not drawn:
        return None
    cols = min(3, len(drawn))
    rows = int(np.ceil(len(drawn) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.9 * rows), squeeze=False)
    image = None
    for ax in axes.ravel():
        ax.axis("off")
    for ax, run in zip(axes.ravel(), drawn):
        ax.axis("on")
        matrix = np.asarray(run["metrics"]["confusion_matrix"], dtype=float)
        percent = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1) * 100
        image = ax.imshow(percent, cmap=SEQUENTIAL, vmin=0, vmax=100)
        for i in range(percent.shape[0]):
            for j in range(percent.shape[1]):
                ax.text(j, i, f"{percent[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if percent[i, j] > 55 else TEXT)
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8, color=TEXT_MUTED)
        ax.set_yticklabels(CLASSES, fontsize=8, color=TEXT_MUTED)
        ax.set_xlabel("Predicted", color=TEXT_MUTED, fontsize=9)
        if ax in axes[:, 0]:
            ax.set_ylabel("True", color=TEXT_MUTED, fontsize=9)
        ax.set_title(f"{pretty(run['name'])}  (accuracy {run['metrics']['accuracy']:.1%})", fontsize=10, color=TEXT, loc="left")
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.6, label="% of the true class")
    fig.suptitle("Validation confusion matrices (each row sums to 100%)", fontsize=12, color=TEXT, x=0.01, ha="left")
    return _save(fig, path)


def plot_per_class_recall(runs, path):
    drawn = [r for r in runs if r["metrics"] is not None]
    if not drawn:
        return None
    colours = assign_colours(drawn)
    width = 0.8 / len(drawn)
    x = np.arange(len(CLASSES))
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for i, run in enumerate(drawn):
        recall = [run["metrics"]["per_class"][c]["recall"] for c in CLASSES]
        ax.bar(x + (i - (len(drawn) - 1) / 2) * width, recall, width * 0.9, color=colours[run["name"]], label=pretty(run["name"]))
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, color=TEXT, fontsize=9)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Recall")
    ax.set_title("Recall per emotion on the validation set", fontsize=10, loc="left")
    _style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=min(len(drawn), 4), frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    return _save(fig, path)



# Everything at once
def make_all(metrics_dir, figures_dir, only: Optional[Sequence[str]] = None) -> dict:
    runs = load_runs(metrics_dir, only)
    if not runs:
        raise ValueError(f"No *_summary.json files in {metrics_dir}. Train the baseline/ablations first.")
    runs, dropped = limit_runs(runs)
    if dropped:
        print(f"Only {MAX_EXPERIMENTS} experiments fit the colour palette; left out: {', '.join(dropped)}")

    figures = Path(figures_dir)
    plotters = {
        "metric_comparison": plot_metric_comparison,
        "validation_curves": plot_validation_curves,
        "overfitting_gap": plot_overfitting_gap,
        "confusion_matrices": plot_confusion_matrices,
        "per_class_recall": plot_per_class_recall,
    }
    saved = {}
    for key, plotter in plotters.items():
        path = plotter(runs, figures / FIGURE_FILES[key])
        if path is not None:
            saved[key] = path
    return saved
