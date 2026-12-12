# Unit test for CNN architecture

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


def test_baseline_output_shape_is_seven_logits():
    model = build_model(make_config())
    out = model(torch.rand(4, 1, 48, 48))
    assert tuple(out.shape) == (4, 7)


def test_baseline_layers_are_two_conv_blocks_with_16_and_32_filters():
    model = build_model(make_config())
    convs = [m for m in model.features if isinstance(m, torch.nn.Conv2d)]
    assert [c.out_channels for c in convs] == [16, 32]
    kinds = {type(m).__name__ for m in model.modules()}
    assert {"Conv2d", "ReLU", "MaxPool2d", "Linear"} <= kinds


def test_baseline_parameter_count():
    # conv1 160 + conv2 4,640 + fc1 (32*12*12*128+128) 589,952 + fc2 903
    assert count_parameters(build_model(make_config())) == 595_655


def test_unknown_architecture_is_an_error():
    with pytest.raises(ValueError):
        build_model(make_config(architecture="resnet50"))


def test_too_many_blocks_for_48x48_is_an_error():
    with pytest.raises(ValueError):
        FERCNN(filters=[8] * 6)


def test_batchnorm_and_dropout_are_not_silently_ignored():
    with pytest.raises(NotImplementedError):
        build_model(make_config(batchnorm=True))
    with pytest.raises(NotImplementedError):
        build_model(make_config(dropout=0.3))


def test_same_seed_gives_same_initial_weights():
    torch.manual_seed(7)
    a = build_model(make_config())
    torch.manual_seed(7)
    b = build_model(make_config())
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def test_gradients_flow_to_every_parameter():
    model = build_model(make_config())
    loss = torch.nn.functional.cross_entropy(model(torch.rand(4, 1, 48, 48)), torch.tensor([0, 1, 2, 3]))
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())

