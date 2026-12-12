"""Tests for the Task 1 data pipeline (Req 1 loading/partitions, Req 2 preprocessing).

Run with:  python -m pytest tests/test_data.py -q
Uses a tiny synthetic dataset in a temp folder, so the real FER2013 images are
not needed.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data  # noqa: E402


def _make_split(root: Path, per_class: dict, lowercase=False, size=48):
    rng = np.random.default_rng(0)
    for name in data.CLASSES:
        folder = root / (name.lower() if lowercase else name)
        folder.mkdir(parents=True)
        for i in range(per_class[name]):
            arr = rng.integers(0, 256, (size, size), dtype=np.uint8)
            Image.fromarray(arr, mode="L").save(folder / f"img_{i}.jpg")


@pytest.fixture
def fake_repo(tmp_path):
    train_counts = dict(zip(data.CLASSES, [20, 10, 20, 30, 20, 20, 20]))
    test_counts = dict(zip(data.CLASSES, [5, 5, 5, 5, 5, 5, 5]))
    _make_split(tmp_path / "data/raw/train", train_counts)
    _make_split(tmp_path / "data/raw/test", test_counts, lowercase=True)
    config = {
        "seed": 42,
        "data": {
            "train_dir": "data/raw/train",
            "test_dir": "data/raw/test",
            "processed_dir": "data/processed",
            "val_split": 0.2,
            "image_size": 48,
            "batch_size": 8,
            "num_workers": 0,
        },
    }
    return tmp_path, config


def test_scan_uses_project_label_order_and_ignores_folder_case(fake_repo):
    base, _ = fake_repo
    samples = data.scan_folder(base / "data/raw/test")  # lowercase folders
    assert len(samples) == 35
    for path, label in samples:
        assert path.parent.name.lower() == data.CLASSES[label].lower()
    # Neutral is index 6 (not alphabetical position 4)
    assert data.CLASS_TO_IDX["Neutral"] == 6


def test_class_counts(fake_repo):
    base, _ = fake_repo
    counts = data.class_counts(data.scan_folder(base / "data/raw/train"))
    assert counts["Disgust"] == 10 and counts["Happy"] == 30
    assert list(counts) == data.CLASSES


def test_split_is_stratified_disjoint_and_reproducible(fake_repo):
    base, _ = fake_repo
    samples = data.scan_folder(base / "data/raw/train")
    train, val = data.make_train_val_split(samples, 0.2, seed=42)
    assert len(train) + len(val) == len(samples)
    assert not {p for p, _ in train} & {p for p, _ in val}
    val_counts = data.class_counts(val)
    assert val_counts["Disgust"] == 2 and val_counts["Happy"] == 6  # 20% per class
    train2, val2 = data.make_train_val_split(samples, 0.2, seed=42)
    assert val == val2 and train == train2


def test_test_set_never_overlaps_train_or_val(fake_repo):
    base, config = fake_repo
    parts = data.prepare_partitions(config, base)
    test_paths = {p for p, _ in parts["test"]}
    assert not test_paths & {p for p, _ in parts["train"]}
    assert not test_paths & {p for p, _ in parts["val"]}


def test_manifest_round_trip(fake_repo):
    base, config = fake_repo
    parts = data.prepare_partitions(config, base)
    loaded = data.load_split_manifest(base / "data/processed/val_split.csv", base)
    assert loaded == parts["val"]


def test_distribution_table_has_totals(fake_repo):
    base, config = fake_repo
    parts = data.prepare_partitions(config, base)
    table = data.distribution_table(parts)
    assert table.loc["TOTAL", "train_count"] + table.loc["TOTAL", "val_count"] == 140
    assert table.loc["TOTAL", "test_count"] == 35


def test_preprocessing_shape_dtype_range():
    arr = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)  # colour, wrong size
    x = data.preprocess_image(arr, 48)
    assert tuple(x.shape) == (1, 1, 48, 48)
    assert str(x.dtype) == "torch.float32"
    assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0


def test_dataloader_batches(fake_repo):
    base, config = fake_repo
    loaders, _ = data.get_dataloaders(config, base)
    x, y = next(iter(loaders["train"]))
    assert tuple(x.shape[1:]) == (1, 48, 48) and x.shape[0] == y.shape[0] == 8
    assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0
    assert int(y.max()) < data.NUM_CLASSES