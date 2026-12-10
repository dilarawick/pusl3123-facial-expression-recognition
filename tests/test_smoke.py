"""Smoke tests for the project skeleton (no torch / dataset images needed).

Run with:  python -m pytest tests/ -q
Guards the two easiest mistakes to make in this coursework:
  1. label order drifting between training and the webcam overlay, and
  2. a missing class folder in the DLE dataset layout.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import CLASSES, NUM_CLASSES  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_seven_classes_in_fer2013_order():
    assert NUM_CLASSES == 7
    assert CLASSES == [
        "Angry",
        "Disgust",
        "Fear",
        "Happy",
        "Sad",
        "Surprise",
        "Neutral",
    ]


def test_dataset_class_folders_exist():
    for split in ("train", "test"):
        for class_name in CLASSES:
            folder = REPO_ROOT / "data" / "raw" / split / class_name
            assert folder.is_dir(), f"Missing dataset folder: {folder}"
