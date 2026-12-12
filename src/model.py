"""CNN architectures (Task 1 baseline + Task 2 improvements).

Responsibilities (TODO - implement in PyTorch):
  1. ``baseline_cnn``: 2 convolutional blocks (conv -> activation -> pooling,
     16 then 32 filters) + fully connected head, 1-channel 48x48 input,
     7-class output. This is the Task 1 model evaluated in the report.
  2. ``deeper_cnn``: 3 convolutional blocks (32/64/128 filters) for Task 2 exp4.
  3. Optional BatchNorm and Dropout flags driven by configs/ablation/exp1.
  4. A factory ``build_model(config)`` that reads configs/*.yaml and returns
     the configured network, so training, evaluation and webcam inference all
     construct the IDENTICAL architecture.

Input contract: float tensor of shape (N, 1, 48, 48), values in [0, 1]
(same normalisation as training - see src/data.py / src/webcam.py).
"""

# TODO: nn.Module definitions + build_model(config) factory belong here.

# Baseline CNN architecture for FER2013 facial expression recognition.
from __future__ import annotations

from typing import Dict, Tuple

from torch import nn

from src.data import NUM_CLASSES

# Filters per conv block for the named architectures.
ARCHITECTURES: Dict[str, Tuple[int, ...]] = {
    "baseline_cnn": (16, 32),
}



#  CNN architecture

class FERCNN(nn.Module):
    def __init__(
        self,
        filters=(16, 32),
        in_channels: int = 1,
        num_classes: int = NUM_CLASSES,
        image_size: int = 48,
        kernel_size: int = 3,
        hidden_units: int = 128,
    ):
        super().__init__()
        filters = tuple(int(f) for f in filters)
        if len(filters) == 0 or min(filters) < 1:
            raise ValueError("filters must be a non-empty list of positive integers")
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd so 'same' padding keeps the size")
        if image_size // (2 ** len(filters)) < 1:
            raise ValueError(
                f"{len(filters)} pooling blocks are too many for a "
                f"{image_size}x{image_size} input"
            )

        # Each block: convolution -> ReLU activation -> 2x2 max pooling.
        layers = []
        channels = in_channels
        for out_channels in filters:
            layers += [
                nn.Conv2d(channels, out_channels, kernel_size, padding=kernel_size // 2),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2),
            ]
            channels = out_channels
        self.features = nn.Sequential(*layers)

        # Every pooling layer halves the height and width (rounding down).
        side = image_size // (2 ** len(filters))
        flat_features = channels * side * side
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_features, hidden_units),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_units, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def baseline_cnn(**kwargs) -> FERCNN:
    return FERCNN(filters=ARCHITECTURES["baseline_cnn"], **kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Build the network described by a config (configs/*.yaml). Training,
# evaluation and the webcam app all call this so they get the same network.
def build_model(config: dict) -> FERCNN:
    model_cfg = config["model"]
    name = model_cfg.get("architecture", "baseline_cnn")

    # Not handled by this model yet: fail loudly instead of silently ignoring.
    if model_cfg.get("batchnorm") or float(model_cfg.get("dropout") or 0) > 0:
        raise NotImplementedError(
            "model.batchnorm / model.dropout will be added later "
            
        )

    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture '{name}'. Available: {', '.join(ARCHITECTURES)}")

    return FERCNN(
        filters=ARCHITECTURES[name],
        in_channels=model_cfg.get("in_channels", 1),
        num_classes=model_cfg.get("num_classes", NUM_CLASSES),
        image_size=(config.get("data") or {}).get("image_size", 48),
        kernel_size=model_cfg.get("kernel_size", 3),
        hidden_units=model_cfg.get("hidden_units", 128),
    )
