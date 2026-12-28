"""
Controlled-comparison helpers for the Task 2 ablation study

Member A (Inupama)
    Task 2 Req 1  shared seed, split and config for a fair comparison
                  branch: feature-task2-baseline-comparison-setup-inupama

An ablation study is only fair if the baseline and every experiment share the
same seed, validation split, epochs, batch size and preprocessing, and differ
only in the one thing being tested. These helpers check that automatically:

    check_experiment(baseline, experiment)   which keys differ, and is that allowed?
    load_experiment_configs(folder)          read configs/ablation/exp*.yaml
    file_sha256(path)                        fingerprint of the validation split file

Used by scripts/run_ablation.py.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

# Settings that must be identical everywhere (a change here is an error).
PROTECTED_KEYS = (
    "seed",
    "training.epochs",
    "training.loss",
    "preprocessing.grayscale",
    "preprocessing.resize",
    "preprocessing.normalize",
    "model.in_channels",
    "model.num_classes",
    "output.results_dir",
)
PROTECTED_PREFIXES = ("data.",)  # paths, split, image size, batch size, classes

# Differs in every run by design.
IGNORED_KEYS = ("output.checkpoint",)


def flatten(config: dict, prefix: str = "") -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for key, value in (config or {}).items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def diff_configs(base: dict, experiment: dict) -> List[tuple]:
    a, b = flatten(base), flatten(experiment)
    return [(key, a.get(key), b.get(key)) for key in sorted(set(a) | set(b)) if a.get(key) != b.get(key)]


def is_protected(key: str) -> bool:
    return key in PROTECTED_KEYS or key.startswith(PROTECTED_PREFIXES)


def check_experiment(base: dict, experiment: dict) -> dict:
    changes = [c for c in diff_configs(base, experiment) if c[0] not in IGNORED_KEYS]
    changed = [key for key, _, _ in changes]
    errors = [
        f"{key} must match the baseline ({old!r} vs {new!r})"
        for key, old, new in changes
        if is_protected(key)
    ]
    notes = []
    sections = sorted({key.split(".")[0] for key in changed})
    if len(sections) > 1:
        notes.append("changes several sections (" + ", ".join(sections) + "), so it is not a single-variable experiment")
    if not changed:
        notes.append("identical to the baseline apart from the checkpoint path")
    return {"changes": changes, "changed": changed, "errors": errors, "notes": notes}


def format_changes(result: dict) -> str:
    if not result["changes"]:
        return "(no changes)"
    return "; ".join(f"{key}: {old!r} -> {new!r}" for key, old, new in result["changes"])


def load_experiment_configs(configs_dir, only: Optional[Sequence[str]] = None) -> List[dict]:
    experiments = []
    for path in sorted(Path(configs_dir).glob("exp*.yaml")):
        if only and not any(path.stem == o or path.stem.startswith(o) for o in only):
            continue
        with open(path, "r", encoding="utf-8") as f:
            experiments.append({"name": path.stem, "path": path, "config": yaml.safe_load(f)})
    return experiments


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shared_settings(config: dict) -> dict:
    training = config.get("training") or {}
    data = config.get("data") or {}
    return {
        "seed": config.get("seed"),
        "val_split": data.get("val_split"),
        "image_size": data.get("image_size"),
        "batch_size": data.get("batch_size"),
        "epochs": training.get("epochs"),
    }
