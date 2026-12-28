"""
Task 2 shared output: draw the comparison graphs

Reads the results every run saved in results/metrics/ (baseline and ablations)
and writes the figures for the report into results/figures/:
    ablation_metric_comparison.png, ablation_validation_curves.png,
    ablation_overfitting_gap.png, ablation_confusion_matrices.png,
    ablation_per_class_recall.png

Usage:
    python scripts/make_comparison_graphs.py
    python scripts/make_comparison_graphs.py --only exp1a exp2 exp3   # baseline is always included
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.comparison_plots import make_all  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description="Draw the Task 2 comparison graphs")
    parser.add_argument("--base-dir", default=str(REPO_ROOT))
    parser.add_argument("--metrics-dir", default="results/metrics")
    parser.add_argument("--figures-dir", default="results/figures")
    parser.add_argument("--only", nargs="*", default=None, help="run names or prefixes to include")
    args = parser.parse_args(argv)

    base = Path(args.base_dir)
    try:
        saved = make_all(base / args.metrics_dir, base / args.figures_dir, args.only)
    except ValueError as err:
        sys.exit(str(err))
    for path in saved.values():
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
