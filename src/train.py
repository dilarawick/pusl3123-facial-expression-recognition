"""Training loop (Task 1 baseline, Task 2 ablation runs).

Responsibilities (TODO - implement):
  1. Train/val loop for a given config: CrossEntropyLoss (optionally
     class-weighted), Adam (configurable), lr/scheduler from YAML.
  2. Track per-epoch train/validation loss and accuracy; save curves to
     results/figures/ and metrics to results/metrics/.
  3. Early stopping / best-validation checkpoint saving to the config's
     output.checkpoint path (model selection uses VALIDATION accuracy only).
  4. Reproducibility: seed everything from config.seed (default 42).

All ablation runs must share: the same validation split, seed, epochs,
batch size and evaluation metrics - only the one experimental variable changes.
"""

# TODO: train_one_epoch / validate / train_model(config, ...) belong here.


from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn

from src import data as data_module
from src.evaluate import plot_training_curves
from src.model import build_model, count_parameters

REPO_ROOT = Path(__file__).resolve().parent.parent



#  Loss, optimiser, hyperparameters

DEFAULT_TRAINING = {
    "epochs": 20,
    "optimizer": "adam",
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "momentum": 0.9,  
    "loss": "cross_entropy",
    "class_weighted": False,
    "scheduler": None,  
    "step_size": 10,  
    "gamma": 0.1,  
    "early_stopping_patience": None,  
}
OPTIMIZERS = ("adam", "adamw", "sgd", "rmsprop")
SCHEDULERS = (None, "cosine", "step", "plateau")


def get_hyperparameters(config: dict) -> dict:
    hp = dict(DEFAULT_TRAINING)
    hp.update(config.get("training") or {})
    hp["optimizer"] = str(hp["optimizer"]).lower()
    hp["loss"] = str(hp["loss"]).lower()
    if isinstance(hp["scheduler"], str):
        hp["scheduler"] = None if hp["scheduler"].lower() == "none" else hp["scheduler"].lower()
    hp["seed"] = int(config.get("seed", 42))
    hp["batch_size"] = int((config.get("data") or {}).get("batch_size", 64))

    if int(hp["epochs"]) < 1:
        raise ValueError("training.epochs must be at least 1")
    if float(hp["learning_rate"]) <= 0:
        raise ValueError("training.learning_rate must be positive")
    if float(hp["weight_decay"]) < 0:
        raise ValueError("training.weight_decay cannot be negative")
    if hp["optimizer"] not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer '{hp['optimizer']}'. Available: {OPTIMIZERS}")
    if hp["scheduler"] not in SCHEDULERS:
        raise ValueError(f"Unknown scheduler '{hp['scheduler']}'. Available: {SCHEDULERS}")
    if hp["loss"] != "cross_entropy":
        raise ValueError("Only training.loss: cross_entropy is supported")
    patience = hp["early_stopping_patience"]
    if patience is not None and int(patience) < 1:
        raise ValueError("training.early_stopping_patience must be at least 1 (or null)")
    return hp


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")



# larger weight. Pass the counts of the TRAINING split only.
def class_weights_from_counts(counts: Sequence[int]) -> torch.Tensor:
    counts = np.asarray(counts, dtype=np.float64)
    weights = counts.sum() / (len(counts) * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


def build_loss(config: dict, class_weights=None, device=None) -> nn.Module:
    hp = get_hyperparameters(config)
    weight = None
    if hp["class_weighted"]:
        if class_weights is None:
            raise ValueError("training.class_weighted is true but no class_weights were given")
        weight = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    return nn.CrossEntropyLoss(weight=weight)


def build_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    hp = get_hyperparameters(config)
    params = [p for p in model.parameters() if p.requires_grad]
    lr = float(hp["learning_rate"])
    wd = float(hp["weight_decay"])
    if hp["optimizer"] == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if hp["optimizer"] == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if hp["optimizer"] == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=float(hp["momentum"]), weight_decay=wd)
    return torch.optim.RMSprop(params, lr=lr, weight_decay=wd)


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict):
    hp = get_hyperparameters(config)
    name = hp["scheduler"]
    if name is None:
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(hp["epochs"]))
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=int(hp["step_size"]), gamma=float(hp["gamma"])
        )
    
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )



#  Training pipeline (train loop)

# One pass over a loader. Gradients and weight updates only when an optimiser

# is given (training); otherwise the model is evaluated without gradients.
def _run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            batch = labels.size(0)
            total_loss += loss.item() * batch
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += batch
    return total_loss / seen, correct / seen


def train_one_epoch(model, loader, criterion, optimizer, device):
    return _run_epoch(model, loader, criterion, device, optimizer)


def validate(model, loader, criterion, device):
    return _run_epoch(model, loader, criterion, device)


def train_model(
    config: dict,
    base_dir=REPO_ROOT,
    run_name: Optional[str] = None,
    partitions=None,
    device=None,
    verbose: bool = True,
    config_path: Optional[str] = None,
) -> dict:
    base = Path(base_dir)
    hp = get_hyperparameters(config)
    out_cfg = config.get("output") or {}
    checkpoint_rel = out_cfg.get("checkpoint") or f"models/{run_name or 'model'}.pth"
    run_name = run_name or Path(checkpoint_rel).stem
    checkpoint = base / checkpoint_rel
    metrics_dir = base / out_cfg.get("results_dir", "results") / "metrics"

    # Same seed => same weight initialisation, shuffling and validation split.
    set_seed(hp["seed"])
    device = torch.device(device) if device is not None else get_device()
    loaders, _ = data_module.get_dataloaders(config, base, partitions)

    model = build_model(config).to(device)
    params = count_parameters(model)

    # Class weights come from the TRAINING split only. Validation always uses
    # plain cross-entropy so validation loss is comparable across all runs.
    class_weights = None
    if hp["class_weighted"]:
        counts = data_module.class_counts(loaders["train"].dataset.samples)
        class_weights = class_weights_from_counts([counts[c] for c in data_module.CLASSES])
    criterion = build_loss(config, class_weights, device)
    val_criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)

    if verbose:
        print(
            f"[{run_name}] {config['model'].get('architecture', 'baseline_cnn')} | "
            f"{params:,} parameters | {hp['optimizer']} lr={hp['learning_rate']} "
            f"| {hp['epochs']} epochs | device={device}"
        )

    history = []
    best = {"val_acc": -1.0}
    epochs_without_improvement = 0
    patience = hp["early_stopping_patience"]
    started = time.time()

    for epoch in range(1, int(hp["epochs"]) + 1):
        epoch_start = time.time()
        train_loss, train_acc = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        val_loss, val_acc = validate(model, loaders["val"], val_criterion, device)
        lr_used = optimizer.param_groups[0]["lr"]

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        elif scheduler is not None:
            scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": lr_used,
                "seconds": round(time.time() - epoch_start, 2),
            }
        )
        if verbose:
            print(
                f"epoch {epoch:>3}/{hp['epochs']}  "
                f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
                f"val loss {val_loss:.4f} acc {val_acc:.4f} | lr {lr_used:.2g}"
            )

        # Keep the weights of the best VALIDATION accuracy epoch.
        if val_acc > best["val_acc"]:
            best = {
                "epoch": epoch,
                "val_acc": val_acc,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "train_loss": train_loss,
            }
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if patience is not None and epochs_without_improvement >= int(patience):
                if verbose:
                    print(f"Early stopping: no validation improvement for {patience} epochs")
                break

    summary = {
        "run_name": run_name,
        "config_file": config_path,
        "architecture": config["model"].get("architecture", "baseline_cnn"),
        "trainable_params": params,
        "optimizer": hp["optimizer"],
        "learning_rate": hp["learning_rate"],
        "weight_decay": hp["weight_decay"],
        "scheduler": hp["scheduler"],
        "class_weighted": bool(hp["class_weighted"]),
        "batch_size": hp["batch_size"],
        "seed": hp["seed"],
        "epochs_configured": int(hp["epochs"]),
        "epochs_run": len(history),
        "best_epoch": best["epoch"],
        "best_val_acc": best["val_acc"],
        "best_val_loss": best["val_loss"],
        "train_acc_at_best": best["train_acc"],
        "train_loss_at_best": best["train_loss"],
        "train_seconds": round(time.time() - started, 1),
        "device": str(device),
        "checkpoint": checkpoint_rel,
        "config": config,
    }

    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / f"{run_name}_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    with open(metrics_dir / f"{run_name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    figures_dir = base / out_cfg.get("results_dir", "results") / "figures"
    plot_training_curves(
        history,
        save_path=figures_dir / f"{run_name}_curves.png",
        title=f"{run_name} Training & Validation Curves",
    )

    if verbose:
        print(
            f"[{run_name}] best val acc {best['val_acc']:.4f} at epoch {best['epoch']} "
            f"-> {checkpoint_rel}"
        )
    return {"summary": summary, "history": history}



def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train a FER2013 CNN from a YAML config")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--base-dir", default=str(REPO_ROOT))
    parser.add_argument("--epochs", type=int, default=None, help="override training.epochs")
    parser.add_argument("--run-name", default=None, help="default: checkpoint file name")
    args = parser.parse_args(argv)

    base = Path(args.base_dir)
    config = data_module.load_config(base / args.config)
    if args.epochs is not None:
        config = copy.deepcopy(config)
        config.setdefault("training", {})["epochs"] = args.epochs
    train_model(config, base, run_name=args.run_name, config_path=args.config)


if __name__ == "__main__":
    main()
