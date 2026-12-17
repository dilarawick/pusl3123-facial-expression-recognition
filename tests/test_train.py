
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data  
from src import train  
from src.model import build_model  


def make_config(**training):
    cfg = {
        "seed": 42,
        "data": {
            "train_dir": "data/raw/train",
            "test_dir": "data/raw/test",
            "processed_dir": "data/processed",
            "val_split": 0.2,
            "image_size": 48,
            "batch_size": 16,
            "num_workers": 0,
        },
        "model": {"architecture": "baseline_cnn", "in_channels": 1, "num_classes": 7},
        "training": {
            "epochs": 3,
            "optimizer": "adam",
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "loss": "cross_entropy",
            "class_weighted": False,
            "scheduler": None,
        },
        "output": {"checkpoint": "models/test_run.pth", "results_dir": "results"},
    }
    cfg["training"].update(training)
    return cfg


def make_images(root: Path, per_class: int):
    rng = np.random.default_rng(0)
    for i, name in enumerate(data.CLASSES):
        folder = root / name
        folder.mkdir(parents=True)
        for k in range(per_class):
            arr = np.clip(20 + 32 * i + rng.normal(0, 4, (48, 48)), 0, 255).astype(np.uint8)
            Image.fromarray(arr, mode="L").save(folder / f"img_{k}.png")


@pytest.fixture
def fake_repo(tmp_path):
    make_images(tmp_path / "data/raw/train", 20)
    make_images(tmp_path / "data/raw/test", 3)
    return tmp_path



def test_defaults_are_filled_in():
    hp = train.get_hyperparameters({})
    assert hp["epochs"] == 20 and hp["optimizer"] == "adam" and hp["learning_rate"] == 0.001
    assert hp["scheduler"] is None and hp["seed"] == 42 and hp["batch_size"] == 64


def test_config_values_override_defaults():
    hp = train.get_hyperparameters(make_config(optimizer="SGD", learning_rate=0.05, scheduler="none"))
    assert hp["optimizer"] == "sgd" and hp["learning_rate"] == 0.05 and hp["scheduler"] is None


@pytest.mark.parametrize(
    "bad",
    [
        {"optimizer": "lion"},
        {"learning_rate": 0},
        {"epochs": 0},
        {"weight_decay": -1},
        {"scheduler": "warp"},
        {"loss": "mse"},
        {"early_stopping_patience": 0},
    ],
)
def test_invalid_hyperparameters_are_rejected(bad):
    with pytest.raises(ValueError):
        train.get_hyperparameters(make_config(**bad))


@pytest.mark.parametrize(
    "name,cls",
    [
        ("adam", torch.optim.Adam),
        ("adamw", torch.optim.AdamW),
        ("sgd", torch.optim.SGD),
        ("rmsprop", torch.optim.RMSprop),
    ],
)
def test_build_optimizer_types_and_settings(name, cls):
    model = build_model(make_config())
    opt = train.build_optimizer(model, make_config(optimizer=name, learning_rate=0.02, weight_decay=0.01))
    assert isinstance(opt, cls)
    assert opt.param_groups[0]["lr"] == 0.02
    assert opt.param_groups[0]["weight_decay"] == 0.01


def test_sgd_uses_momentum():
    opt = train.build_optimizer(build_model(make_config()), make_config(optimizer="sgd", momentum=0.8))
    assert opt.param_groups[0]["momentum"] == 0.8


def test_build_scheduler_options():
    cfg = make_config()
    opt = train.build_optimizer(build_model(cfg), cfg)
    assert train.build_scheduler(opt, make_config(scheduler=None)) is None
    assert isinstance(train.build_scheduler(opt, make_config(scheduler="cosine")),
                      torch.optim.lr_scheduler.CosineAnnealingLR)
    assert isinstance(train.build_scheduler(opt, make_config(scheduler="step")),
                      torch.optim.lr_scheduler.StepLR)
    assert isinstance(train.build_scheduler(opt, make_config(scheduler="plateau")),
                      torch.optim.lr_scheduler.ReduceLROnPlateau)


def test_class_weights_give_rare_classes_more_weight():
    weights = train.class_weights_from_counts([100, 10, 50])
    assert weights[1] > weights[2] > weights[0]
    assert float(weights[0]) == pytest.approx(160 / (3 * 100), rel=1e-5)
    assert torch.isfinite(train.class_weights_from_counts([5, 0])).all()


def test_build_loss_plain_and_weighted():
    plain = train.build_loss(make_config())
    assert isinstance(plain, torch.nn.CrossEntropyLoss) and plain.weight is None
    weighted_cfg = make_config(class_weighted=True)
    with pytest.raises(ValueError):
        train.build_loss(weighted_cfg)
    weighted = train.build_loss(weighted_cfg, class_weights=[1.0, 2.0, 3.0])
    assert weighted.weight.tolist() == [1.0, 2.0, 3.0]


def test_set_seed_makes_random_numbers_repeat():
    train.set_seed(5)
    a = torch.rand(3)
    train.set_seed(5)
    assert torch.equal(a, torch.rand(3))



def test_training_learns_and_writes_outputs(fake_repo):
    result = train.train_model(make_config(epochs=4), fake_repo, verbose=False)
    summary, history = result["summary"], result["history"]

    assert len(history) == 4 and summary["epochs_run"] == 4
    assert summary["best_val_acc"] > 0.5  # chance is 1/7
    assert history[-1]["train_loss"] < history[0]["train_loss"]

    assert (fake_repo / "models/test_run.pth").exists()
    assert (fake_repo / "results/metrics/test_run_history.csv").exists()
    saved = json.loads((fake_repo / "results/metrics/test_run_summary.json").read_text())
    assert saved["run_name"] == "test_run" and saved["config"]["seed"] == 42

    # the saved checkpoint is a plain state_dict for the same architecture
    model = build_model(make_config())
    model.load_state_dict(torch.load(fake_repo / "models/test_run.pth"))


def test_same_config_gives_identical_runs(fake_repo):
    first = train.train_model(make_config(), fake_repo, verbose=False)["history"]
    second = train.train_model(make_config(), fake_repo, verbose=False)["history"]
    for a, b in zip(first, second):
        assert a["train_loss"] == pytest.approx(b["train_loss"], abs=1e-6)
        assert a["val_acc"] == b["val_acc"]


def test_early_stopping_stops_when_validation_does_not_improve(fake_repo):
    # a near-zero learning rate means validation accuracy never improves
    cfg = make_config(epochs=10, learning_rate=1e-12, early_stopping_patience=2)
    summary = train.train_model(cfg, fake_repo, verbose=False)["summary"]
    assert summary["epochs_run"] == 3 and summary["best_epoch"] == 1


def test_class_weighted_and_plateau_scheduler_run(fake_repo):
    cfg = make_config(epochs=2, class_weighted=True, scheduler="plateau")
    summary = train.train_model(cfg, fake_repo, verbose=False)["summary"]
    assert summary["class_weighted"] is True and summary["epochs_run"] == 2


def test_checkpoint_holds_the_best_validation_epoch(fake_repo):
    cfg = make_config(epochs=3)
    result = train.train_model(cfg, fake_repo, verbose=False)
    best = max(result["history"], key=lambda h: h["val_acc"])
    assert result["summary"]["best_epoch"] == best["epoch"]
    model = build_model(cfg)
    model.load_state_dict(torch.load(fake_repo / "models/test_run.pth"))
    loaders, _ = data.get_dataloaders(cfg, fake_repo)
    _, val_acc = train.validate(model, loaders["val"], torch.nn.CrossEntropyLoss(), torch.device("cpu"))
    assert val_acc == pytest.approx(best["val_acc"])


def test_main_runs_from_a_config_file(fake_repo):
    import yaml

    (fake_repo / "configs").mkdir()
    with open(fake_repo / "configs/test.yaml", "w") as f:
        yaml.safe_dump(copy.deepcopy(make_config()), f)
    train.main(["--config", "configs/test.yaml", "--base-dir", str(fake_repo), "--epochs", "1"])
    saved = json.loads((fake_repo / "results/metrics/test_run_summary.json").read_text())
    assert saved["epochs_run"] == 1 and saved["config_file"] == "configs/test.yaml"
