"""Task 1 entry point: train and evaluate the baseline CNN.

Usage:
    python scripts/train_baseline.py --config configs/baseline.yaml

Outputs: models/baseline.pth, training/val curves and confusion matrix in
results/figures/, metrics table in results/metrics/. Validation split is
derived from data/raw/train only; the test set is not touched here.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Optional, Sequence

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data as data_module  # noqa: E402
from src.evaluate import evaluate  # noqa: E402
from src.model import build_model  # noqa: E402
from src.train import REPO_ROOT, get_device, train_model  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the Task 1 baseline CNN")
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

    result = train_model(config, base, run_name=args.run_name, config_path=args.config)
    summary = result["summary"]

    out_cfg = config.get("output") or {}
    results_dir = base / out_cfg.get("results_dir", "results")
    checkpoint_path = base / summary["checkpoint"]
    device = get_device()

    loaders, _ = data_module.get_dataloaders(config, base)
    model = build_model(config).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    evaluate(
        model,
        loaders["val"],
        device=device,
        criterion=torch.nn.CrossEntropyLoss(),
        run_name=summary["run_name"],
        split="val",
        results_dir=results_dir,
        save_outputs=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()
