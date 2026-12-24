"""
Task 2 - show what the data augmentation does (figure for the report)

Saves a grid with one training image per class: the original on the left and
five random augmented versions next to it. Uses the augmentation list from the
config (default: configs/ablation/exp2_data_augmentation.yaml).

Usage:
    python scripts/preview_augmentation.py
    python scripts/preview_augmentation.py --config configs/ablation/exp2_data_augmentation.yaml
Output: results/figures/augmentation_examples.png
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from src import data as data_module  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description="Preview the training augmentation")
    parser.add_argument("--config", default="configs/ablation/exp2_data_augmentation.yaml")
    parser.add_argument("--base-dir", default=str(REPO_ROOT))
    parser.add_argument("--versions", type=int, default=5, help="augmented copies per class")
    parser.add_argument("--out", default="results/figures/augmentation_examples.png")
    args = parser.parse_args(argv)

    base = Path(args.base_dir)
    config = data_module.load_config(base / args.config)
    names = (config.get("preprocessing") or {}).get("augmentation") or []
    if not names:
        sys.exit(f"{args.config} has no preprocessing.augmentation list, nothing to preview.")

    size = config["data"].get("image_size", 48)
    plain = data_module.build_transforms(size)
    augment = data_module.build_train_transforms(config)

    # first training image of every class, in CLASSES order
    samples = data_module.scan_folder(base / config["data"]["train_dir"])
    first = {}
    for path, label in samples:
        first.setdefault(label, path)

    torch.manual_seed(config.get("seed", 42))
    columns = args.versions + 1
    fig, axes = plt.subplots(len(first), columns, figsize=(1.5 * columns, 1.5 * len(first)))
    for row, label in enumerate(sorted(first)):
        with Image.open(first[label]) as img:
            image = img.convert("L")
        versions = [plain(image)] + [augment(image) for _ in range(args.versions)]
        for col, tensor in enumerate(versions):
            ax = axes[row][col]
            ax.imshow(tensor[0], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(data_module.CLASSES[label], rotation=0, ha="right", va="center", fontsize=9)
            if row == 0:
                ax.set_title("original" if col == 0 else f"augmented {col}", fontsize=8)
    fig.suptitle("Training augmentation: " + ", ".join(names), fontsize=9)
    fig.tight_layout()

    out = base / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
