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


def test_dropout_is_not_silently_ignored():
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



# ----------------------------- Task 2: batch normalisation ------------------
def bn_layers(model):
    return [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]


def test_batchnorm_adds_one_layer_per_conv_block():
    model = build_model(make_config(batchnorm=True))
    assert [b.num_features for b in bn_layers(model)] == [16, 32]
    assert bn_layers(build_model(make_config())) == []  # baseline has none
    assert tuple(model(torch.rand(4, 1, 48, 48)).shape) == (4, 7)


def test_batchnorm_goes_between_conv_and_relu():
    model = build_model(make_config(batchnorm=True))
    names = [type(m).__name__ for m in model.features]
    assert names == ["Conv2d", "BatchNorm2d", "ReLU", "MaxPool2d"] * 2


def test_batchnorm_parameter_count():
    # per block: conv bias (c) removed, batch norm scale+shift (2c) added => +c
    baseline = count_parameters(build_model(make_config()))
    assert count_parameters(build_model(make_config(batchnorm=True))) == baseline + 16 + 32


def test_batchnorm_false_keeps_the_baseline_unchanged():
    a = build_model(make_config(batchnorm=False))
    b = build_model(make_config())
    assert count_parameters(a) == count_parameters(b) == 595_655


def test_batchnorm_statistics_update_in_train_mode_only():
    model = build_model(make_config(batchnorm=True))
    x = torch.rand(8, 1, 48, 48) + 1.0
    model.eval()
    model(x)
    assert all(float(b.running_mean.abs().sum()) == 0.0 for b in bn_layers(model))
    model.train()
    model(x)
    assert any(float(b.running_mean.abs().sum()) > 0.0 for b in bn_layers(model))


def test_eval_mode_gives_the_same_output_for_the_same_input():
    model = build_model(make_config(batchnorm=True))
    model.train()
    model(torch.rand(8, 1, 48, 48))
    model.eval()
    x = torch.rand(3, 1, 48, 48)
    assert torch.equal(model(x), model(x))


def test_checkpoint_keeps_the_batchnorm_statistics():
    trained = build_model(make_config(batchnorm=True))
    trained.train()
    trained(torch.rand(8, 1, 48, 48) + 1.0)
    state = trained.state_dict()
    assert any(k.endswith("running_mean") for k in state)
    restored = build_model(make_config(batchnorm=True))
    restored.load_state_dict(state)
    trained.eval()
    restored.eval()
    x = torch.rand(2, 1, 48, 48)
    assert torch.allclose(trained(x), restored(x))
