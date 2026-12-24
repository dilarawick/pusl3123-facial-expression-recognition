"""
FER2013 Data Pipeline & Preprocessing (Task 1)

Loads the FER2013 dataset, checks class distribution, creates a reproducible
80/20 train/validation split (seed 42) while keeping the test set separate,
and preprocesses images into 48x48 grayscale tensors in [0, 1].

Note: Labels follow a fixed order (Angry, Disgust, Fear, Happy, Sad, Surprise,
Neutral) rather than alphabetical folder sorting.

Usage:
    python -m src.data --config configs/baseline.yaml
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# FER2013 order used throughout the project: index 0..6.
CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# A sample is (image path, integer label in CLASSES order).
Sample = Tuple[Path, int]

REPO_ROOT = Path(__file__).resolve().parent.parent


# Req 1 - Load FER2013, class distribution, partitions

def load_config(path) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_class_dir(root: Path, class_name: str) -> Path:
    for child in root.iterdir():
        if child.is_dir() and child.name.lower() == class_name.lower():
            return child
    raise FileNotFoundError(f"Class folder '{class_name}' not found inside {root}")


def scan_folder(root) -> List[Sample]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {root}. See data/README.md for the layout."
        )
    samples: List[Sample] = []
    for class_name in CLASSES:
        class_dir = _resolve_class_dir(root, class_name)
        label = CLASS_TO_IDX[class_name]
        files = sorted(
            p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        samples.extend((p, label) for p in files)
    return samples


def class_counts(samples: Sequence[Sample]) -> Dict[str, int]:
    counts = np.bincount([label for _, label in samples], minlength=NUM_CLASSES)
    return {name: int(counts[i]) for i, name in enumerate(CLASSES)}


def distribution_table(partitions: Dict[str, Sequence[Sample]]):
    import pandas as pd

    table = pd.DataFrame(index=CLASSES)
    table.index.name = "class"
    for name, samples in partitions.items():
        counts = class_counts(samples)
        table[f"{name}_count"] = [counts[c] for c in CLASSES]
        total = max(sum(counts.values()), 1)
        table[f"{name}_pct"] = [round(100 * counts[c] / total, 2) for c in CLASSES]
    count_cols = [c for c in table.columns if c.endswith("_count")]
    pct_cols = [c for c in table.columns if c.endswith("_pct")]
    table.loc["TOTAL"] = table[count_cols + pct_cols].sum().round(2)
    table[count_cols] = table[count_cols].astype(int)
    return table


def plot_class_distribution(
    partitions: Dict[str, Sequence[Sample]], save_path=None, show: bool = False
):
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(partitions)
    width = 0.8 / len(names)
    x = np.arange(NUM_CLASSES)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, name in enumerate(names):
        counts = class_counts(partitions[name])
        vals = [counts[c] for c in CLASSES]
        bars = ax.bar(x + i * width, vals, width, label=name)
        ax.bar_label(bars, fontsize=7, padding=1)
    ax.set_xticks(x + width * (len(names) - 1) / 2)
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("Number of images")
    ax.set_title("FER2013 class distribution")
    ax.legend()
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def make_train_val_split(
    train_samples: Sequence[Sample], val_split: float = 0.2, seed: int = 42
) -> Tuple[List[Sample], List[Sample]]:
    from sklearn.model_selection import train_test_split

    labels = [label for _, label in train_samples]
    train_idx, val_idx = train_test_split(
        np.arange(len(train_samples)),
        test_size=val_split,
        stratify=labels,
        random_state=seed,
        shuffle=True,
    )
    train = [train_samples[i] for i in sorted(train_idx)]
    val = [train_samples[i] for i in sorted(val_idx)]
    return train, val


def save_split_manifest(samples: Sequence[Sample], csv_path, base_dir=None) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "class"])
        for path, label in samples:
            p = Path(path)
            if base_dir is not None:
                try:
                    p = p.relative_to(base_dir)
                except ValueError:
                    pass
            writer.writerow([p.as_posix(), label, CLASSES[label]])


def load_split_manifest(csv_path, base_dir=None) -> List[Sample]:
    samples: List[Sample] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = Path(row["path"])
            if base_dir is not None and not p.is_absolute():
                p = Path(base_dir) / p
            samples.append((p, int(row["label"])))
    return samples


def prepare_partitions(config: dict, base_dir=REPO_ROOT, write_manifests: bool = True):
    base_dir = Path(base_dir)
    d = config["data"]
    seed = config.get("seed", 42)

    all_train = scan_folder(base_dir / d["train_dir"])
    test = scan_folder(base_dir / d["test_dir"])
    train, val = make_train_val_split(all_train, d.get("val_split", 0.2), seed)

    if write_manifests:
        out = base_dir / d.get("processed_dir", "data/processed")
        save_split_manifest(train, out / "train_split.csv", base_dir)
        save_split_manifest(val, out / "val_split.csv", base_dir)
    return {"train": train, "val": val, "test": test}


# Req 2 - Preprocessing (grayscale, resize, normalise, tensors)
# Pixel values are scaled to [0, 1] (uint8 / 255). The model input contract is a
# float tensor (N, 1, 48, 48) in [0, 1]. The webcam app must call the same
# ``preprocess_image`` so inference sees exactly what training saw.
def build_transforms(image_size: int = 48):
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),  # HxW uint8 -> 1xHxW float32 scaled to [0, 1]
        ]
    )


# Training-time augmentation (Task 2, data augmentation experiment).
# The names come from `preprocessing.augmentation` in the YAML config, e.g.
#   [horizontal_flip, rotation_10deg, zoom_0.1, translation_0.1]
# They are applied to the TRAINING images only. Validation and test images
# always use build_transforms(), so every model is scored on the same inputs.
AUGMENTATION_HELP = "horizontal_flip, rotation_<degrees>deg, zoom_<fraction>, translation_<fraction>"


def parse_augmentation(names) -> dict:
    settings = {"flip": False, "degrees": 0.0, "zoom": 0.0, "shift": 0.0}
    number = r"(\d+(?:\.\d+)?)"
    for name in names or []:
        key = str(name).strip().lower()
        if key == "horizontal_flip":
            settings["flip"] = True
            continue
        for field, pattern in (
            ("degrees", rf"rotation_{number}deg"),
            ("zoom", rf"zoom_{number}"),
            ("shift", rf"translation_{number}"),
        ):
            match = re.fullmatch(pattern, key)
            if match:
                settings[field] = float(match.group(1))
                break
        else:
            raise ValueError(f"Unknown augmentation '{name}'. Supported: {AUGMENTATION_HELP}")
    if settings["degrees"] > 180:
        raise ValueError("rotation must be at most 180 degrees")
    if not 0 <= settings["zoom"] < 1:
        raise ValueError("zoom must be a fraction between 0 and 1")
    if not 0 <= settings["shift"] < 1:
        raise ValueError("translation must be a fraction between 0 and 1")
    return settings


# With an empty augmentation list this is exactly the same pipeline as
# build_transforms(), so the baseline is unchanged.
def build_train_transforms(config: dict):
    from torchvision import transforms

    size = (config.get("data") or {}).get("image_size", 48)
    aug = parse_augmentation((config.get("preprocessing") or {}).get("augmentation"))

    steps = [transforms.Grayscale(num_output_channels=1)]
    if aug["flip"]:
        steps.append(transforms.RandomHorizontalFlip(p=0.5))
    if aug["degrees"] or aug["zoom"] or aug["shift"]:
        steps.append(
            transforms.RandomAffine(
                degrees=aug["degrees"],
                translate=(aug["shift"], aug["shift"]) if aug["shift"] else None,
                scale=(1 - aug["zoom"], 1 + aug["zoom"]) if aug["zoom"] else None,
                fill=0,
            )
        )
    steps += [transforms.Resize((size, size)), transforms.ToTensor()]
    return transforms.Compose(steps)


def preprocess_image(image, image_size: int = 48):
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    return build_transforms(image_size)(image).unsqueeze(0)


class FERDataset(Dataset):

    def __init__(self, samples: Sequence[Sample], transform=None):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("L")  
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def get_dataloaders(config: dict, base_dir=REPO_ROOT, partitions=None):
    d = config["data"]
    size = d.get("image_size", 48)
    seed = config.get("seed", 42)
    if partitions is None:
        partitions = prepare_partitions(config, base_dir)

    eval_tfm = build_transforms(size)
    train_tfm = build_train_transforms(config)
    generator = torch.Generator().manual_seed(seed)  
    common = dict(
        batch_size=d.get("batch_size", 64),
        num_workers=d.get("num_workers", 0),
        pin_memory=torch.cuda.is_available(),
    )
    loaders = {
        "train": DataLoader(
            FERDataset(partitions["train"], train_tfm), shuffle=True, generator=generator, **common
        ),
        "val": DataLoader(FERDataset(partitions["val"], eval_tfm), shuffle=False, **common),
        "test": DataLoader(FERDataset(partitions["test"], eval_tfm), shuffle=False, **common),
    }
    return loaders, partitions


# Command-line check: python -m src.data --config configs/baseline.yaml

def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="FER2013 data check (Task 1, Req 1-2)")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--base-dir", default=str(REPO_ROOT))
    args = parser.parse_args(argv)

    base = Path(args.base_dir)
    config = load_config(base / args.config)
    parts = prepare_partitions(config, base)

    table = distribution_table(parts)
    print(table.to_string())

    metrics_dir = base / config["output"]["results_dir"] / "metrics"
    figures_dir = base / config["output"]["results_dir"] / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(metrics_dir / "class_distribution.csv")
    plot_class_distribution(parts, figures_dir / "class_distribution.png")
    print(f"\nSaved {metrics_dir / 'class_distribution.csv'}")
    print(f"Saved {figures_dir / 'class_distribution.png'}")

    loaders, _ = get_dataloaders(config, base, parts)
    x, y = next(iter(loaders["train"]))
    print(
        f"\nBatch check: images {tuple(x.shape)} {x.dtype} "
        f"range [{x.min():.2f}, {x.max():.2f}], labels {tuple(y.shape)}"
    )


if __name__ == "__main__":
    main()