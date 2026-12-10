# Model checkpoints

Checkpoints (`.pth` / `.pt`) are **git-ignored** (`.gitignore`) because they
are large binary files. Expected checkpoints once training is implemented:

| File | Produced by | Notes |
|------|-------------|-------|
| `models/baseline.pth` | `scripts/train_baseline.py` (Task 1) | Baseline CNN checkpoint |
| `models/ablation/exp*.pth` | `scripts/run_ablation.py` (Task 2) | One per ablation experiment |
| `models/final_model.pth` | Best Task 2 configuration (Task 3) | **Must be included in the DLE source-code ZIP** so examiners can run `scripts/realtime_demo.py` as submitted |

Config for the final model: `configs/final_model.yaml` (architecture must
match `final_model.pth` exactly — the webcam script builds the network from
this config and loads these weights).

During development you may also commit checkpoints via Git LFS instead, but
the DLE ZIP is the assessed artefact: verify the demo runs from a fresh
unzip + `pip install -r requirements.txt` before submitting.
