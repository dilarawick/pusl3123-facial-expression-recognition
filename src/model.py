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
