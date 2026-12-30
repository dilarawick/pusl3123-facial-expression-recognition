# Unit tests for the learning rate range test - Task 2

import copy
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402
from src import lr_finder as lf  # noqa: E402
from src.model import build_model  # noqa: E402

spec = importlib.util.spec_from_file_location("find_learning_rate", ROOT / "scripts/find_learning_rate.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)

MODEL_CFG = {"data": {"image_size": 48}, "model": {"architecture": "baseline_cnn", "in_channels": 1, "num_classes": 7}}


def tiny_loader(n=64, batch=16):
    torch.manual_seed(0)
    labels = torch.arange(n) % 7
    images = torch.rand(n, 1, 48, 48) * 0.1 + (labels.float() / 7).view(-1, 1, 1, 1)
    return DataLoader(TensorDataset(images, labels), batch_size=batch, shuffle=False)


def run(model=None, **kwargs):
    model = model or build_model(MODEL_CFG)
    options = dict(optimizer="adam", start_lr=1e-5, end_lr=1e-1, num_steps=12)
    options.update(kwargs)
    return lf.find_learning_rate(model, tiny_loader(), nn.CrossEntropyLoss(), torch.device("cpu"), **options)


def test_learning_rate_grows_exponentially_from_start_to_end():
    results = run()
    lrs = [r["lr"] for r in results]
    assert len(results) == 12
    assert lrs[0] == pytest.approx(1e-5) and lrs[-1] == pytest.approx(1e-1)
    ratios = np.array(lrs[1:]) / np.array(lrs[:-1])
    assert np.allclose(ratios, ratios[0])


def test_each_result_has_step_lr_loss_and_smoothed_loss():
    row = run()[0]
    assert set(row) == {"step", "lr", "loss", "smoothed_loss"}
    assert row["smoothed_loss"] == pytest.approx(row["loss"])  # bias correction: the first point is the raw loss


def test_the_model_that_was_passed_in_is_not_changed():
    model = build_model(MODEL_CFG)
    before = copy.deepcopy(model.state_dict())
    run(model)
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key])


def test_the_loader_is_reused_when_there_are_more_steps_than_batches():
    assert len(run(num_steps=10)) == 10  # the loader has only 4 batches


@pytest.mark.parametrize("name", ["adam", "adamw", "sgd", "rmsprop"])
def test_every_optimiser_runs(name):
    assert len(run(optimizer=name, num_steps=5, end_lr=1e-2)) == 5


def test_it_stops_early_when_the_loss_blows_up():
    results = run(optimizer="sgd", start_lr=1e-3, end_lr=1e4, num_steps=60)
    assert len(results) < 60
    assert results[-1]["lr"] < 1e4


@pytest.mark.parametrize(
    "kwargs",
    [{"start_lr": 0.1, "end_lr": 0.01}, {"start_lr": 0}, {"num_steps": 1}, {"smoothing": 1.0}],
)
def test_bad_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        run(**kwargs)


def curve(lrs, losses):
    return [{"step": i, "lr": lr, "loss": loss, "smoothed_loss": loss} for i, (lr, loss) in enumerate(zip(lrs, losses))]


def test_suggestion_is_where_the_loss_falls_fastest():
    lrs = np.logspace(-6, 0, 40)
    losses = 2.0 - 1.5 / (1 + np.exp(-3 * (np.log10(lrs) + 3.0)))  # falls fastest at 1e-3
    losses[np.log10(lrs) > -1.0] += 4  # and blows up near the end
    suggestion = lf.suggest_learning_rate(curve(lrs, losses))
    assert 3e-4 <= suggestion <= 3e-3


def test_suggestion_needs_enough_points():
    with pytest.raises(ValueError):
        lf.suggest_learning_rate(curve([1e-5, 1e-4], [2.0, 1.9]))


def test_plot_is_saved(tmp_path):
    path = lf.plot_lr_finder(run(), tmp_path / "figs" / "lr.png", suggested=1e-3)
    assert path.exists() and path.stat().st_size > 5_000


def make_images(root: Path, per_class: int):
    rng = np.random.default_rng(0)
    for i, name in enumerate(data.CLASSES):
        folder = root / name
        folder.mkdir(parents=True)
        for k in range(per_class):
            arr = np.clip(20 + 32 * i + rng.normal(0, 4, (48, 48)), 0, 255).astype(np.uint8)
            Image.fromarray(arr, mode="L").save(folder / f"img_{k}.png")


def test_script_end_to_end(tmp_path, capsys):
    make_images(tmp_path / "data/raw/train", 12)
    make_images(tmp_path / "data/raw/test", 2)
    config = {
        "seed": 42,
        "data": {"train_dir": "data/raw/train", "test_dir": "data/raw/test", "processed_dir": "data/processed",
                 "val_split": 0.2, "image_size": 48, "batch_size": 16, "num_workers": 0},
        "model": {"architecture": "baseline_cnn", "in_channels": 1, "num_classes": 7},
        "training": {"epochs": 1, "optimizer": "adam", "learning_rate": 0.001},
        "output": {"checkpoint": "models/x.pth", "results_dir": "results"},
    }
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/baseline.yaml").write_text(yaml.safe_dump(config))

    script.main(["--base-dir", str(tmp_path), "--steps", "15", "--end-lr", "0.1"])

    rows = list(csv.DictReader(open(tmp_path / "results/metrics/lr_finder_baseline.csv")))
    assert len(rows) == 15
    assert (tmp_path / "results/figures/lr_finder_baseline.png").stat().st_size > 5_000
    assert "Loss falls fastest at about" in capsys.readouterr().out
