import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import train  # noqa: E402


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
    model = torch.nn.Linear(4, 2)
    opt = train.build_optimizer(model, make_config(optimizer=name, learning_rate=0.02, weight_decay=0.01))
    assert isinstance(opt, cls)
    assert opt.param_groups[0]["lr"] == 0.02
    assert opt.param_groups[0]["weight_decay"] == 0.01


def test_sgd_uses_momentum():
    opt = train.build_optimizer(torch.nn.Linear(4, 2), make_config(optimizer="sgd", momentum=0.8))
    assert opt.param_groups[0]["momentum"] == 0.8


def test_build_scheduler_options():
    cfg = make_config()
    opt = train.build_optimizer(torch.nn.Linear(4, 2), cfg)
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
