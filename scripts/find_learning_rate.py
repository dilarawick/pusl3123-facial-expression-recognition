import argparse
import csv
import sys
from pathlib import Path

from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src import data as data_module  
from src import train  
from src.lr_finder import find_learning_rate, plot_lr_finder, suggest_learning_rate  
from src.model import build_model  


def main(argv=None):
    parser = argparse.ArgumentParser(description="Learning rate range test")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--base-dir", default=str(REPO_ROOT))
    parser.add_argument("--start-lr", type=float, default=1e-6)
    parser.add_argument("--end-lr", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--name", default=None, help="name used in the output files (default: config file name)")
    args = parser.parse_args(argv)

    base = Path(args.base_dir)
    config_path = base / args.config
    config = data_module.load_config(config_path)
    name = args.name or config_path.stem
    hp = train.get_hyperparameters(config)

    
    train.set_seed(hp["seed"])
    device = train.get_device()
    loaders, _ = data_module.get_dataloaders(config, base)
    model = build_model(config)

    results = find_learning_rate(
        model, loaders["train"], nn.CrossEntropyLoss(), device,
        optimizer=hp["optimizer"], start_lr=args.start_lr, end_lr=args.end_lr,
        num_steps=args.steps, momentum=hp["momentum"], weight_decay=hp["weight_decay"],
    )
    if len(results) < 5:
        sys.exit("The loss was not finite after fewer than 5 steps. Try a smaller --end-lr.")
    suggested = suggest_learning_rate(results)

    out_cfg = config.get("output") or {}
    results_dir = base / out_cfg.get("results_dir", "results")
    csv_path = results_dir / "metrics" / f"lr_finder_{name}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "lr", "loss", "smoothed_loss"])
        writer.writeheader()
        writer.writerows(results)
    figure = plot_lr_finder(
        results, results_dir / "figures" / f"lr_finder_{name}.png", suggested,
        title=f"Learning rate range test ({hp['optimizer']}, {name})",
    )

    print(f"Tried {len(results)} learning rates from {results[0]['lr']:.1e} to {results[-1]['lr']:.1e}")
    print(f"Loss falls fastest at about {suggested:.1e}  (configured: {hp['learning_rate']:g})")
    print(f"Saved {csv_path}")
    print(f"Saved {figure}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
