import copy
import math
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  
import numpy as np  

from src import train  

LINE_COLOUR = "#257de0"
RAW_COLOUR = "#b8b8b8"
MARK_COLOUR = "#6b6b6b"
TEXT, TEXT_MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def find_learning_rate(
    model,
    loader,
    criterion,
    device,
    optimizer: str = "adam",
    start_lr: float = 1e-6,
    end_lr: float = 1.0,
    num_steps: int = 100,
    momentum: float = 0.9,
    weight_decay: float = 0.0,
    smoothing: float = 0.9,
    diverge_factor: float = 4.0,
) -> List[Dict[str, float]]:
    if not 0 < start_lr < end_lr:
        raise ValueError("start_lr must be positive and smaller than end_lr")
    if num_steps < 2:
        raise ValueError("num_steps must be at least 2")
    if not 0 <= smoothing < 1:
        raise ValueError("smoothing must be at least 0 and below 1")

    trial = copy.deepcopy(model).to(device)
    config = {
        "training": {
            "optimizer": optimizer,
            "learning_rate": start_lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
        }
    }
    opt = train.build_optimizer(trial, config)
    trial.train()

    growth = (end_lr / start_lr) ** (1.0 / (num_steps - 1))
    results = []
    average, best = 0.0, math.inf
    batches = iter(loader)
    for step in range(num_steps):
        try:
            images, labels = next(batches)
        except StopIteration:
            batches = iter(loader)
            images, labels = next(batches)
        lr = start_lr * growth**step
        for group in opt.param_groups:
            group["lr"] = lr

        images, labels = images.to(device), labels.to(device)
        opt.zero_grad(set_to_none=True)
        loss = criterion(trial(images), labels)
        value = float(loss.item())
        if not math.isfinite(value):
            break
        loss.backward()
        opt.step()

        # running average with bias correction so the first points are not pulled to 0
        average = smoothing * average + (1 - smoothing) * value
        smoothed = average / (1 - smoothing ** (step + 1))
        results.append({"step": step, "lr": lr, "loss": value, "smoothed_loss": smoothed})

        best = min(best, smoothed)
        if smoothed > diverge_factor * best:
            break
    return results


def suggest_learning_rate(results: List[Dict[str, float]]) -> float:
    if len(results) < 5:
        raise ValueError("Need at least 5 points to suggest a learning rate")
    lrs = np.array([r["lr"] for r in results])
    loss = np.array([r["smoothed_loss"] for r in results])
    slope = np.gradient(loss, np.log10(lrs))
    # only look up to the lowest loss: after it the loss is rising
    limit = int(np.argmin(loss)) + 1
    if limit < 2:
        limit = len(results)
    return float(lrs[int(np.argmin(slope[:limit]))])


def plot_lr_finder(results, path, suggested: Optional[float] = None, title: str = "Learning rate range test"):
    lrs = [r["lr"] for r in results]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(lrs, [r["loss"] for r in results], color=RAW_COLOUR, linewidth=1, label="loss per batch")
    ax.plot(lrs, [r["smoothed_loss"] for r in results], color=LINE_COLOUR, linewidth=2, label="smoothed loss")
    if suggested is not None:
        ax.axvline(suggested, color=MARK_COLOUR, linestyle="--", linewidth=1, label=f"steepest fall: {suggested:.1e}")
    ax.set_xscale("log")
    
    smoothed = [r["smoothed_loss"] for r in results]
    low, high = min(smoothed), smoothed[0]
    margin = max(high - low, 0.05)
    ax.set_ylim(low - 0.3 * margin, high + 0.5 * margin)
    ax.set_xlabel("Learning rate (log scale)", color=TEXT_MUTED)
    ax.set_ylabel("Training loss", color=TEXT_MUTED)
    ax.set_title(title, fontsize=11, loc="left", color=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, length=0)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(fig)
    return path
