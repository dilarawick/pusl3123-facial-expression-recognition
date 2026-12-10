"""Task 2 entry point: run the ablation study.

Usage:
    python scripts/run_ablation.py --configs configs/ablation/

Runs baseline + every configs/ablation/exp*.yaml under IDENTICAL conditions
(same validation split, seed, epochs, metrics). Each experiment changes ONE
variable vs configs/baseline.yaml (see the header comment in each YAML).
Outputs: one checkpoint + metrics row per experiment in results/metrics/,
plus the comparative table/chart for the report. The best validation model
is then copied into configs/final_model.yaml for Task 3 / final test eval.
"""

# TODO: iterate configs, train each, collect validation metrics into a single
#       comparison table (results/metrics/ablation_results.csv) + chart.
if __name__ == "__main__":
    raise SystemExit(
        "Not implemented yet: implement the src/ pipeline and "
        "scripts/train_baseline.py first."
    )
