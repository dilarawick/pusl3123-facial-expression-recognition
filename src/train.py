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

import random
from typing import Sequence

import numpy as np
import torch
from torch import nn



#  Loss, optimiser, hyperparameters

# Defaults used when a key is missing from the config's `training:` section.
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
    # plateau: halve the learning rate when validation loss stops improving
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
