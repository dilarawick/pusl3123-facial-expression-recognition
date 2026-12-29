# Unit tests for the dropout option (Task 2)

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model import FERCNN, build_model, count_parameters


def make_config(**model):
    cfg = {"architecture": "baseline_cnn", "in_channels": 1, "num_classes": 7}
    cfg.update(model)
    return {"data": {"image_size": 48}, "model": cfg}


def dropout_layers(model):
    return [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]


def test_dropout_zero_adds_no_layer_and_keeps_the_baseline_checkpoint_keys():
    plain = build_model(make_config())
    zero = build_model(make_config(dropout=0.0))
    assert dropout_layers(plain) == [] and dropout_layers(zero) == []
    assert list(plain.state_dict()) == list(zero.state_dict())


def test_missing_or_null_dropout_means_no_dropout():
    assert dropout_layers(build_model(make_config(dropout=None))) == []


def test_dropout_adds_one_layer_with_the_configured_probability():
    layers = dropout_layers(build_model(make_config(dropout=0.3)))
    assert len(layers) == 1 and layers[0].p == pytest.approx(0.3)


def test_dropout_sits_between_the_hidden_layer_and_the_output_layer():
    head = list(build_model(make_config(dropout=0.3)).classifier)
    kinds = [type(m).__name__ for m in head]
    assert kinds == ["Flatten", "Linear", "ReLU", "Dropout", "Linear"]


def test_dropout_adds_no_parameters():
    assert count_parameters(build_model(make_config(dropout=0.5))) == 595_655


def test_dropout_is_random_in_train_mode_and_off_in_eval_mode():
    torch.manual_seed(0)
    model = build_model(make_config(dropout=0.5))
    x = torch.rand(8, 1, 48, 48)
    model.train()
    assert not torch.equal(model(x), model(x))
    model.eval()
    assert torch.equal(model(x), model(x))


def test_dropout_output_shape_and_gradients_still_work():
    model = build_model(make_config(dropout=0.3))
    out = model(torch.rand(4, 1, 48, 48))
    assert tuple(out.shape) == (4, 7)
    torch.nn.functional.cross_entropy(out, torch.tensor([0, 1, 2, 3])).backward()
    assert all(p.grad is not None for p in model.parameters())


def test_dropout_works_together_with_batch_norm():
    model = build_model(make_config(batchnorm=True, dropout=0.3))
    assert len(dropout_layers(model)) == 1
    assert tuple(model(torch.rand(2, 1, 48, 48)).shape) == (2, 7)


@pytest.mark.parametrize("value", [-0.1, 1.0, 1.5])
def test_dropout_outside_zero_to_one_is_rejected(value):
    with pytest.raises(ValueError):
        build_model(make_config(dropout=value))
    with pytest.raises(ValueError):
        FERCNN(dropout=value)


def test_same_seed_gives_the_same_dropout_pattern():
    x = torch.rand(4, 1, 48, 48)
    outs = []
    for _ in range(2):
        torch.manual_seed(3)
        model = build_model(make_config(dropout=0.5))
        model.train()
        outs.append(model(x))
    assert torch.equal(outs[0], outs[1])
