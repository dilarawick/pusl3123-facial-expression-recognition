"""
Task 2 entry point: run the ablation study under identical conditions

Usage:
    python scripts/run_ablation.py --check-only            # compare configs, no training
    python scripts/run_ablation.py                         # baseline + every configs/ablation/exp*.yaml
    python scripts/run_ablation.py --only exp2 exp3        # baseline + the chosen experiments
    python scripts/run_ablation.py --skip-existing         # keep runs that already have results
    python scripts/run_ablation.py --epochs 2              # quick test run

What it does:
  1. Compares every experiment config with configs/baseline.yaml. An experiment
     may change its own setting, but the seed, epochs, loss, preprocessing and
     everything under data: (split, batch size, image size) must match the
     baseline. If one does not, nothing is trained.
  2. Builds ONE train/validation split from the baseline config and uses those
     exact partitions for every run.
  3. Trains each run, then scores its best checkpoint on the validation set
     (accuracy, precision, recall, confusion matrix). The test set is never used.
  4. Writes results/metrics/ablation_setup.json: the shared settings, a
     fingerprint of the validation split, and one entry per run (what it
     changed, status, validation accuracy). A run that fails is recorded and
     the others still run; the exit code is 1 if any run failed.

Per-run outputs (names use the config file name, e.g. exp2_data_augmentation):
    models/ablation/<run>.pth, results/metrics/<run>_summary.json,
    <run>_history.csv, <run>_val_metrics.json, results/figures/<run>_*.png
"""

import argparse
import copy
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from src import data as data_module  # noqa: E402
from src.evaluate import evaluate  # noqa: E402
from src.experiments import (  # noqa: E402
    check_experiment,
    file_sha256,
    format_changes,
    load_experiment_configs,
    shared_settings,
)
from src.model import build_model  # noqa: E402
from src.train import get_device, train_model  # noqa: E402


def run_one(name, config, base, partitions, device, config_path):
    summary = train_model(
        config, base, run_name=name, partitions=partitions, device=device, config_path=config_path
    )["summary"]

    # score the best checkpoint on the validation split (same loader for every run)
    loaders, _ = data_module.get_dataloaders(config, base, partitions)
    model = build_model(config).to(device)
    state = torch.load(base / summary["checkpoint"], map_location=device, weights_only=True)
    model.load_state_dict(state)
    metrics = evaluate(
        model,
        loaders["val"],
        device=device,
        criterion=torch.nn.CrossEntropyLoss(),
        run_name=name,
        split="val",
        results_dir=base / config["output"].get("results_dir", "results"),
        save_outputs=True,
        verbose=True,
    )
    return summary, metrics


def load_finished(name, metrics_dir):
    summary_path = metrics_dir / f"{name}_summary.json"
    metrics_path = metrics_dir / f"{name}_val_metrics.json"
    if summary_path.exists() and metrics_path.exists():
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
        with open(metrics_path, encoding="utf-8") as f:
            return summary, json.load(f)
    return None


def with_epochs(config, epochs):
    config = copy.deepcopy(config)
    if epochs is not None:
        config.setdefault("training", {})["epochs"] = epochs
    return config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the Task 2 ablation study")
    parser.add_argument("--configs", default="configs/ablation", help="folder with exp*.yaml")
    parser.add_argument("--baseline", default="configs/baseline.yaml")
    parser.add_argument("--base-dir", default=str(REPO_ROOT))
    parser.add_argument("--only", nargs="*", default=None, help="experiment names or prefixes, e.g. exp2 exp3")
    parser.add_argument("--epochs", type=int, default=None, help="override training.epochs for ALL runs")
    parser.add_argument("--skip-existing", action="store_true", help="keep runs that already have results")
    parser.add_argument("--check-only", action="store_true", help="only compare the configs")
    args = parser.parse_args(argv)

    base = Path(args.base_dir)
    baseline_cfg = with_epochs(data_module.load_config(base / args.baseline), args.epochs)
    experiments = load_experiment_configs(base / args.configs, args.only)
    if not experiments:
        print(f"No exp*.yaml configs found in {base / args.configs}")
        return 1
    for exp in experiments:
        exp["config"] = with_epochs(exp["config"], args.epochs)
        exp["check"] = check_experiment(baseline_cfg, exp["config"])

    # ---- 1. controlled-comparison check -------------------------------------
    print(f"Comparing every experiment with {args.baseline}\n")
    problems = False
    for exp in experiments:
        print(f"  {exp['name']}: {format_changes(exp['check'])}")
        for note in exp["check"]["notes"]:
            print(f"      note: {note}")
        for error in exp["check"]["errors"]:
            print(f"      ERROR: {error}")
            problems = True
    if problems:
        print("\nNot a fair comparison: fix the ERROR lines above. Nothing was trained.")
        return 1
    if args.check_only:
        print("\nAll experiments change only their own setting.")
        return 0

    # ---- 2. one split for every run -----------------------------------------
    partitions = data_module.prepare_partitions(baseline_cfg, base)
    processed = base / baseline_cfg["data"].get("processed_dir", "data/processed")
    val_hash = file_sha256(processed / "val_split.csv")
    train_hash = file_sha256(processed / "train_split.csv")
    print(f"\nValidation split: {len(partitions['val'])} images (sha256 {val_hash[:12]}...)")

    metrics_dir = base / baseline_cfg["output"].get("results_dir", "results") / "metrics"
    device = get_device()
    runs = [{"name": "baseline", "path": args.baseline, "config": baseline_cfg, "check": None}]
    runs += [{**exp, "path": str(Path(args.configs) / exp["path"].name)} for exp in experiments]

    # ---- 3. train + validate every run --------------------------------------
    records = []
    for run in runs:
        name = run["name"]
        record = {
            "name": name,
            "config_file": str(run["path"]),
            "changes": [key for key, _, _ in run["check"]["changes"]] if run["check"] else [],
        }
        finished = load_finished(name, metrics_dir) if args.skip_existing else None
        try:
            if finished:
                summary, metrics = finished
                record["status"] = "skipped (results already exist)"
            else:
                print(f"\n=== {name} ===")
                summary, metrics = run_one(name, run["config"], base, partitions, device, str(run["path"]))
                record["status"] = "ok"
            record["best_val_acc"] = summary["best_val_acc"]
            record["best_epoch"] = summary["best_epoch"]
            record["val_accuracy"] = metrics["accuracy"]
            record["val_macro_precision"] = metrics["macro_precision"]
            record["val_macro_recall"] = metrics["macro_recall"]
        except Exception as exc:  # keep going: one broken experiment must not stop the others
            record["status"] = f"failed: {type(exc).__name__}: {exc}"
            print(f"\nFAILED {name}: {type(exc).__name__}: {exc}")
        records.append(record)

    # ---- 4. record the shared setup + summary -------------------------------
    split_unchanged = file_sha256(processed / "val_split.csv") == val_hash
    setup = {
        "shared_settings": shared_settings(baseline_cfg),
        "validation_split_sha256": val_hash,
        "train_split_sha256": train_hash,
        "validation_split_unchanged_during_runs": split_unchanged,
        "num_train": len(partitions["train"]),
        "num_val": len(partitions["val"]),
        "runs": records,
    }
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "ablation_setup.json", "w", encoding="utf-8") as f:
        json.dump(setup, f, indent=2)

    print(f"\n{'run':<32}{'status':<34}{'val acc':>9}{'macro P':>9}{'macro R':>9}")
    for r in records:
        if "val_accuracy" in r:
            numbers = f"{r['val_accuracy']:>9.4f}{r['val_macro_precision']:>9.4f}{r['val_macro_recall']:>9.4f}"
        else:
            numbers = ""
        print(f"{r['name']:<32}{r['status'][:32]:<34}{numbers}")
    print(f"\nSaved {metrics_dir / 'ablation_setup.json'}")

    failed = [r["name"] for r in records if r["status"].startswith("failed")]
    if failed:
        print("Failed runs: " + ", ".join(failed))
    if not split_unchanged:
        print("WARNING: the validation split file changed while the runs were going.")
    return 1 if failed or not split_unchanged else 0


if __name__ == "__main__":
    sys.exit(main())

