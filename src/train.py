"""Training loop (Task 1 baseline, Task 2 ablation runs).

Responsibilities (TODO - implement):
  1. Train/val loop for a given config: CrossEntropyLoss (optionally
     class-weighted), Adam (configurable), lr/scheduler from YAML.
  2. Track per-epoch train/validation loss and accuracy; save curves to
     results/figures/ and metrics to results/metrics/.
  3. Early stopping / best-validation checkpoint saving to the config's
     output.checkpoint path (model selection uses VALIDATION accuracy only).
  4. Reproducibility: seed everything from config.seed (default 42).

All ablation runs must share: the same validation split, seed, epochs,
batch size and evaluation metrics - only the one experimental variable changes.
"""

# TODO: train_one_epoch / validate / train_model(config, ...) belong here.
