"""Final evaluation on the held-out FER2013 test set.

Usage:
    python scripts/evaluate_final.py --config configs/final_model.yaml \
        --checkpoint models/final_model.pth

IMPORTANT: run this ONCE, after the final model has been selected on the
validation set (Task 2). The test set must not influence training, tuning,
or model selection. Outputs the headline accuracy / precision / recall and
confusion matrix reported in the report (results/figures/, results/metrics/).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data as data_module  # noqa: E402
from src.evaluate import evaluate  # noqa: E402
from src.model import build_model  # noqa: E402
from src.train import REPO_ROOT, get_device  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Final evaluation on the held-out FER2013 test set")
    parser.add_argument("--config", default="configs/final_model.yaml")
    parser.add_argument("--checkpoint", default="models/final_model.pth")
    parser.add_argument("--base-dir", default=str(REPO_ROOT))
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args(argv)

    base = Path(args.base_dir)
    config = data_module.load_config(base / args.config)
    checkpoint_path = base / args.checkpoint
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Train/select your final model first."
        )

    out_cfg = config.get("output") or {}
    results_dir = base / out_cfg.get("results_dir", "results")
    run_name = args.run_name or checkpoint_path.stem
    device = get_device()

    loaders, _ = data_module.get_dataloaders(config, base)
    model = build_model(config).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    evaluate(
        model,
        loaders["test"],
        device=device,
        criterion=torch.nn.CrossEntropyLoss(),
        run_name=run_name,
        split="test",
        results_dir=results_dir,
        save_outputs=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()
