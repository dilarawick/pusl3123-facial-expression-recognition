import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from src.data import CLASSES

EXCLUDE = ("final_model",)
IGNORED_KEYS = ("output.",)
TABLE_FILES = {
    "summary": "ablation_summary.csv",
    "per_class_recall": "ablation_per_class_recall.csv",
    "per_class_f1": "ablation_per_class_f1.csv",
    "markdown": "ablation_tables.md",
}


def _read_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_runs(metrics_dir, only: Optional[Sequence[str]] = None, exclude: Sequence[str] = EXCLUDE) -> List[dict]:
    metrics_dir = Path(metrics_dir)
    runs = []
    for path in sorted(metrics_dir.glob("*_summary.json")):
        name = path.name[: -len("_summary.json")]
        if name in exclude:
            continue
        if only and name != "baseline" and not any(name == o or name.startswith(o) for o in only):
            continue
        summary = _read_json(path)
        if not summary or "best_val_acc" not in summary:
            continue
        runs.append({"name": name, "summary": summary, "metrics": _read_json(metrics_dir / f"{name}_val_metrics.json")})
    # the baseline always comes first, the rest in name order
    runs.sort(key=lambda r: (r["name"] != "baseline", r["name"]))
    return runs


def pretty(name: str) -> str:
    return name.replace("_", " ")


def _flatten(node, prefix="") -> Dict[str, object]:
    flat = {}
    for key, value in (node or {}).items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, path + "."))
        else:
            flat[path] = value
    return flat


def describe_change(run: dict, baseline: Optional[dict]) -> str:
    if baseline is None or run["name"] == "baseline":
        return "none (baseline)" if run["name"] == "baseline" else "-"
    mine = _flatten(run["summary"].get("config"))
    base = _flatten(baseline["summary"].get("config"))
    parts = []
    for key in sorted(set(mine) | set(base)):
        if key.startswith(IGNORED_KEYS):
            continue
        if mine.get(key) != base.get(key):
            parts.append(f"{key.split('.', 1)[-1]}: {base.get(key)} -> {mine.get(key)}")
    return "; ".join(parts) if parts else "none"


def _pct(value):
    return None if value is None else round(100 * float(value), 2)


def _macro_f1(metrics) -> Optional[float]:
    if not metrics or not metrics.get("per_class"):
        return None
    values = [metrics["per_class"][c]["f1"] for c in CLASSES if c in metrics["per_class"]]
    return sum(values) / len(values) if values else None


SUMMARY_COLUMNS = [
    "Run", "Change vs baseline", "Parameters", "Best epoch", "Train acc (%)", "Val acc (%)",
    "Change in val acc (points)", "Macro precision (%)", "Macro recall (%)", "Macro F1 (%)",
    "Train - val gap (points)", "Rank",
]
SIGNED_COLUMNS = ("Change in val acc (points)",)
BEST_COLUMNS = ("Val acc (%)", "Macro precision (%)", "Macro recall (%)", "Macro F1 (%)")


def build_summary_rows(runs: List[dict]) -> List[dict]:
    baseline = runs[0] if runs and runs[0]["name"] == "baseline" else None
    base_acc = baseline["summary"]["best_val_acc"] if baseline else None
    ranking = sorted(runs, key=lambda r: -r["summary"]["best_val_acc"])
    rank = {r["name"]: i + 1 for i, r in enumerate(ranking)}

    rows = []
    for run in runs:
        s, m = run["summary"], run["metrics"]
        acc = s["best_val_acc"]
        train_acc = s.get("train_acc_at_best")
        rows.append(
            {
                "Run": run["name"],
                "Change vs baseline": describe_change(run, baseline),
                "Parameters": s.get("trainable_params"),
                "Best epoch": s.get("best_epoch"),
                "Train acc (%)": _pct(train_acc),
                "Val acc (%)": _pct(acc),
                "Change in val acc (points)": None if base_acc is None or run is baseline else round(100 * (acc - base_acc), 2),
                "Macro precision (%)": _pct(m["macro_precision"]) if m else None,
                "Macro recall (%)": _pct(m["macro_recall"]) if m else None,
                "Macro F1 (%)": _pct(_macro_f1(m)),
                "Train - val gap (points)": None if train_acc is None else round(100 * (train_acc - acc), 2),
                "Rank": rank[run["name"]],
            }
        )
    return rows


def build_per_class_rows(runs: List[dict], key: str) -> List[dict]:
    rows = []
    for emotion in CLASSES:
        row = {"Emotion": emotion}
        for run in runs:
            per_class = (run["metrics"] or {}).get("per_class") or {}
            value = per_class.get(emotion, {}).get(key)
            row[run["name"]] = _pct(value)
        rows.append(row)
    return rows


def write_csv(rows: List[dict], columns: Sequence[str], path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({c: ("" if row.get(c) is None else row[c]) for c in columns})
    return path


def _cell(value, bold=False, signed=False):
    if value is None:
        return "n/a"
    if isinstance(value, str):
        text = value
    elif isinstance(value, float):
        text = f"{value:+.1f}" if signed else f"{value:.1f}"
    else:
        text = f"{value:,}" if value >= 10_000 else str(value)
    return f"**{text}**" if bold else text


def markdown_table(rows: List[dict], columns: Sequence[str], best_columns: Sequence[str] = (), best_by_row=False) -> str:
    best = {}
    if best_by_row:
        for i, row in enumerate(rows):
            values = [row[c] for c in columns[1:] if row[c] is not None]
            best[i] = max(values) if values else None
    else:
        for col in best_columns:
            values = [r[col] for r in rows if r[col] is not None]
            best[col] = max(values) if values else None

    header = [pretty(c) for c in columns] if best_by_row else list(columns)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for i, row in enumerate(rows):
        cells = []
        for col in columns:
            value = row[col]
            if col == columns[0] and isinstance(value, str):
                cells.append(pretty(value))
                continue
            if best_by_row:
                is_best = col != columns[0] and value is not None and value == best[i]
            else:
                is_best = col in best_columns and value is not None and value == best[col]
            cells.append(_cell(value, is_best, signed=col in SIGNED_COLUMNS))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def make_all(metrics_dir, out_dir, only: Optional[Sequence[str]] = None) -> Dict[str, Path]:
    runs = load_runs(metrics_dir, only)
    if not runs:
        raise ValueError(f"No *_summary.json results found in {metrics_dir}. Run scripts/run_ablation.py first.")
    out_dir = Path(out_dir)
    names = [r["name"] for r in runs]

    summary_rows = build_summary_rows(runs)
    recall_rows = build_per_class_rows(runs, "recall")
    f1_rows = build_per_class_rows(runs, "f1")
    class_columns = ["Emotion"] + names

    saved = {
        "summary": write_csv(summary_rows, SUMMARY_COLUMNS, out_dir / TABLE_FILES["summary"]),
        "per_class_recall": write_csv(recall_rows, class_columns, out_dir / TABLE_FILES["per_class_recall"]),
        "per_class_f1": write_csv(f1_rows, class_columns, out_dir / TABLE_FILES["per_class_f1"]),
    }

    text = "\n\n".join(
        [
            "## Summary of all runs (validation set)",
            markdown_table(summary_rows, SUMMARY_COLUMNS, BEST_COLUMNS),
            "Best value in each score column is in bold. Rank 1 = highest validation accuracy. "
            "A negative gap means the model scored higher on validation than on training at its best epoch.",
            "## Recall per emotion (%)",
            markdown_table(recall_rows, class_columns, best_by_row=True),
            "## F1 per emotion (%)",
            markdown_table(f1_rows, class_columns, best_by_row=True),
        ]
    )
    md_path = out_dir / TABLE_FILES["markdown"]
    md_path.write_text(text + "\n", encoding="utf-8")
    saved["markdown"] = md_path
    return saved
