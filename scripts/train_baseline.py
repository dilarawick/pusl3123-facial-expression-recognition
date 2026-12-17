"""Task 1 entry point: train and evaluate the baseline CNN.

Usage:
    python scripts/train_baseline.py --config configs/baseline.yaml

Outputs: models/baseline.pth, training/val curves and confusion matrix in
results/figures/, metrics table in results/metrics/. Validation split is
derived from data/raw/train only; the test set is not touched here.
"""

# TODO: parse --config, build data/model, train (src.train), evaluate on val
#       (src.evaluate), save checkpoint + figures + metrics.
"""if __name__ == "__main__":
    raise SystemExit(
        "Not implemented yet: implement src/data.py, src/model.py, "
        "src/train.py and src/evaluate.py, then wire up this entry point."
    )"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.train import main  # noqa: E402

if __name__ == "__main__":
    main()

