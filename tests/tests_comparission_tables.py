import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import comparison_tables as ct  
from src.data import CLASSES  

spec = importlib.util.spec_from_file_location("make_comparison_tables", ROOT / "scripts/make_comparison_tables.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)

BASE_CONFIG = {
    "seed": 42,
    "model": {"batchnorm": False, "dropout": 0.0},
    "training": {"learning_rate": 0.001, "weight_decay": 0.0},
    "output": {"checkpoint": "models/baseline.pth"},
}


def write_run(folder: Path, name: str, val_acc: float, train_acc: float, config=None, metrics=True, recall=0.4):
    config = config or BASE_CONFIG
    summary = {
        "run_name": name, "best_val_acc": val_acc, "train_acc_at_best": train_acc, "best_epoch": 7,
        "trainable_params": 595655, "config": config,
    }
    (folder / f"{name}_summary.json").write_text(json.dumps(summary))
    if metrics:
        per_class = {c: {"precision": 0.5, "recall": recall, "f1": 0.45, "support": 100} for c in CLASSES}
        per_class["Happy"]["recall"] = 0.9
        data = {"accuracy": val_acc, "macro_precision": 0.5, "macro_recall": 0.4, "per_class": per_class,
                "confusion_matrix": [[0] * 7] * 7}
        (folder / f"{name}_val_metrics.json").write_text(json.dumps(data))


def changed(config, **updates):
    new = json.loads(json.dumps(config))
    for dotted, value in updates.items():
        section, key = dotted.split("__")
        new[section][key] = value
    new["output"]["checkpoint"] = "models/other.pth"
    return new


@pytest.fixture
def metrics_dir(tmp_path):
    folder = tmp_path / "metrics"
    folder.mkdir()
    write_run(folder, "baseline", 0.50, 0.60)
    write_run(folder, "exp1b_dropout", 0.55, 0.62, changed(BASE_CONFIG, model__dropout=0.3), recall=0.5)
    write_run(folder, "exp2_data_augmentation", 0.48, 0.52, changed(BASE_CONFIG, training__learning_rate=0.0005))
    return folder


def test_baseline_comes_first_then_name_order(metrics_dir):
    assert [r["name"] for r in ct.load_runs(metrics_dir)] == ["baseline", "exp1b_dropout", "exp2_data_augmentation"]


def test_only_filters_by_prefix_and_keeps_the_baseline(metrics_dir):
    assert [r["name"] for r in ct.load_runs(metrics_dir, only=["exp1"])] == ["baseline", "exp1b_dropout"]


def test_final_model_and_unfinished_runs_are_left_out(metrics_dir):
    write_run(metrics_dir, "final_model", 0.9, 0.9)
    (metrics_dir / "broken_summary.json").write_text(json.dumps({"run_name": "broken"}))
    assert {r["name"] for r in ct.load_runs(metrics_dir)} == {"baseline", "exp1b_dropout", "exp2_data_augmentation"}


def test_change_is_described_from_the_saved_configs(metrics_dir):
    runs = ct.load_runs(metrics_dir)
    rows = {r["Run"]: r for r in ct.build_summary_rows(runs)}
    assert rows["baseline"]["Change vs baseline"] == "none (baseline)"
    assert rows["exp1b_dropout"]["Change vs baseline"] == "dropout: 0.0 -> 0.3"
    assert rows["exp2_data_augmentation"]["Change vs baseline"] == "learning_rate: 0.001 -> 0.0005"


def test_checkpoint_path_difference_is_not_reported_as_a_change(metrics_dir):
    runs = ct.load_runs(metrics_dir)
    assert "checkpoint" not in " ".join(r["Change vs baseline"] for r in ct.build_summary_rows(runs))


def test_summary_numbers(metrics_dir):
    rows = {r["Run"]: r for r in ct.build_summary_rows(ct.load_runs(metrics_dir))}
    best = rows["exp1b_dropout"]
    assert best["Val acc (%)"] == 55.0 and best["Train acc (%)"] == 62.0
    assert best["Change in val acc (points)"] == 5.0
    assert best["Train - val gap (points)"] == 7.0
    assert rows["exp2_data_augmentation"]["Change in val acc (points)"] == -2.0
    assert rows["baseline"]["Change in val acc (points)"] is None
    assert best["Macro F1 (%)"] == 45.0


def test_rank_follows_validation_accuracy(metrics_dir):
    rows = {r["Run"]: r["Rank"] for r in ct.build_summary_rows(ct.load_runs(metrics_dir))}
    assert rows == {"baseline": 2, "exp1b_dropout": 1, "exp2_data_augmentation": 3}


def test_per_class_rows_have_one_row_per_emotion_and_one_column_per_run(metrics_dir):
    runs = ct.load_runs(metrics_dir)
    rows = ct.build_per_class_rows(runs, "recall")
    assert [r["Emotion"] for r in rows] == CLASSES
    happy = rows[CLASSES.index("Happy")]
    assert happy["baseline"] == 90.0 and happy["exp1b_dropout"] == 90.0
    assert rows[0]["exp1b_dropout"] == 50.0 and rows[0]["baseline"] == 40.0


def test_markdown_bolds_the_best_value_in_each_score_column(metrics_dir):
    runs = ct.load_runs(metrics_dir)
    text = ct.markdown_table(ct.build_summary_rows(runs), ct.SUMMARY_COLUMNS, ct.BEST_COLUMNS)
    dropout_line = [line for line in text.splitlines() if "exp1b dropout" in line][0]
    assert "**55.0**" in dropout_line
    baseline_line = [line for line in text.splitlines() if line.startswith("| baseline")][0]
    assert text.count("**55.0**") == 1
    assert "| 50.0 | n/a |" in baseline_line 
    assert "+5.0" in dropout_line and "-2.0" in text


def test_missing_metrics_show_as_na_not_a_crash(metrics_dir, tmp_path):
    write_run(metrics_dir, "exp3_class_weighted_loss", 0.51, 0.55, changed(BASE_CONFIG, training__weight_decay=0.1), metrics=False)
    saved = ct.make_all(metrics_dir, tmp_path / "tables")
    text = saved["markdown"].read_text(encoding="utf-8")
    line = [l for l in text.splitlines() if l.startswith("| exp3 class weighted loss")][0]
    assert "n/a" in line
    rows = list(csv.DictReader(open(saved["summary"], encoding="utf-8")))
    exp3 = [r for r in rows if r["Run"] == "exp3_class_weighted_loss"][0]
    assert exp3["Macro precision (%)"] == "" and exp3["Val acc (%)"] == "51.0"


def test_make_all_writes_three_csv_files_and_one_markdown_file(metrics_dir, tmp_path):
    saved = ct.make_all(metrics_dir, tmp_path / "tables")
    assert set(saved) == set(ct.TABLE_FILES)
    for path in saved.values():
        assert path.exists() and path.stat().st_size > 100
    rows = list(csv.DictReader(open(saved["per_class_recall"], encoding="utf-8")))
    assert len(rows) == 7 and list(rows[0]) == ["Emotion", "baseline", "exp1b_dropout", "exp2_data_augmentation"]
    text = saved["markdown"].read_text(encoding="utf-8")
    assert text.count("## ") == 3 and "exp2 data augmentation" in text


def test_no_results_gives_a_clear_error(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No \\*_summary.json"):
        ct.make_all(tmp_path / "empty", tmp_path / "out")


def test_script_end_to_end(metrics_dir, tmp_path, capsys):
    base = tmp_path / "project"
    (base / "results").mkdir(parents=True)
    metrics_dir.rename(base / "results/metrics")
    script.main(["--base-dir", str(base)])
    assert (base / "results/tables/ablation_tables.md").exists()
    out = capsys.readouterr().out
    assert "Summary of all runs" in out and "Saved" in out
