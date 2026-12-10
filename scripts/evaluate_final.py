"""Final evaluation on the held-out FER2013 test set.

Usage:
    python scripts/evaluate_final.py --config configs/final_model.yaml \
        --checkpoint models/final_model.pth

IMPORTANT: run this ONCE, after the final model has been selected on the
validation set (Task 2). The test set must not influence training, tuning,
or model selection. Outputs the headline accuracy / precision / recall and
confusion matrix reported in the report (results/figures/, results/metrics/).
"""

# TODO: load final config + checkpoint, evaluate on data/raw/test, save
#       metrics + confusion matrix.
if __name__ == "__main__":
    raise SystemExit(
        "Not implemented yet: implement the src/ pipeline first."
    )
