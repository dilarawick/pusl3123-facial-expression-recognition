# pusl3123-facial-expression-recognition
Real-time facial expression recognition with a PyTorch CNN trained on FER2013, with an OpenCV webcam demo.

**Module:** PUSL3123 (Assessment 2) — Facial Expression Recognition Using Deep Learning
**Status:** Folder structure / skeleton. Implementation is added module by module
(`src/`, `scripts/`); see the task mapping below.

## Coursework deliverables (submit all three via DLE)

| # | Deliverable | Location in this repo |
|---|-------------|-----------------------|
| 1 | Implementation Report (PDF, 3,000 words excl. references/appendices/Individual Contributions) | `report/` (source: `main.tex` + `references.bib`; final compiled PDF placed here) |
| 2 | Source code (ZIP: dataset prep, training, evaluation, real-time inference + this README) | Repo root (`src/`, `scripts/`, `configs/`, `models/`, `requirements.txt`) |
| 3 | Video demonstration (MP4, 4–5 minutes) | Record to `video/` locally (git-ignored), upload the MP4 via DLE. Storyboard: `video/README.md` |

Plus, as a report appendix: the signed Generative AI Declaration form (DLE/Programme Page).
It is excluded from the word count. This assessment is **Partnered Work**: generative AI
use is required as an integral part, with transparency (A1 idea generation, A2 planning/
structuring, A4 language refinement are the acceptable uses listed in the brief).

## Folder structure

```
.
├── .gitignore                  # dataset, checkpoints, videos, logs are NOT committed
├── README.md                   # this file (also shipped in the source-code ZIP)
├── requirements.txt
├── configs/
│   ├── baseline.yaml           # Task 1 baseline CNN + training hyperparameters
│   ├── final_model.yaml        # TODO: copy in the best ablation config after Task 2
│   └── ablation/
│       ├── exp1_batchnorm_dropout.yaml   # Task 2 Exp 1: BatchNorm + Dropout
│       ├── exp2_data_augmentation.yaml   # Task 2 Exp 2: data augmentation
│       ├── exp3_class_weighted_loss.yaml # Task 2 Exp 3: class-weighted loss
│       ├── exp4_deeper_cnn.yaml          # Task 2 Exp 4: deeper CNN
│       └── exp5_learning_rate.yaml       # Task 2 Exp 5 (optional extra): LR/schedule
├── data/
│   ├── README.md               # REQUIRED dataset placement + split rules - read first
│   ├── raw/
│   │   ├── train/              # DLE training folder, 7 class subfolders (git-ignored images)
│   │   └── test/               # DLE test folder, 7 class subfolders (FINAL eval only)
│   └── processed/              # generated stratified train/val split (git-ignored)
├── models/
│   ├── README.md               # checkpoint rules (final_model.pth goes in the DLE ZIP)
│   └── *.pth                   # git-ignored; include the selected checkpoint in the ZIP
├── notebooks/
│   └── 01_eda.ipynb            # Task 1: class distribution, sample images
├── report/
│   ├── README.md               # build/word-count/submission notes
│   ├── main.tex                # report skeleton (sections per brief)
│   ├── references.bib
│   ├── figures/                # copies of final figures used in the report
│   └── *.pdf                   # final compiled report (tracked)
├── results/
│   ├── figures/                # training/val curves, confusion matrices, ablation charts
│   ├── metrics/                # accuracy / precision / recall tables (CSV/JSON)
│   └── logs/                   # per-run training logs (git-ignored except .gitkeep)
├── scripts/                    # runnable entry points (see "How to run")
│   ├── train_baseline.py       # Task 1
│   ├── run_ablation.py         # Task 2 (all experiments, same validation set)
│   ├── evaluate_final.py       # final test-set evaluation + confusion matrix
│   └── realtime_demo.py        # Task 3 webcam demo (final model only)
├── src/                        # reusable implementation
│   ├── __init__.py
│   ├── data.py                 # Task 1: CLASSES, preprocessing, augmentation, splits
│   ├── model.py                # Task 1/2: baseline + improved CNN architectures
│   ├── train.py                # Task 1/2: training loop, early stopping, checkpoints
│   ├── evaluate.py             # Task 1/2: accuracy, precision, recall, confusion matrix
│   └── webcam.py               # Task 3: OpenCV face detection + live inference
├── tests/
│   └── test_smoke.py           # structure / class-order smoke tests
└── video/
    └── README.md               # 4-5 min demonstration storyboard (upload MP4 via DLE)
```

## Dataset placement (critical — see `data/README.md` for the full rules)

1. Copy the DLE-provided FER2013 folders into `data/raw/train/` and `data/raw/test/`,
   each containing exactly these 7 subfolders (48×48 grayscale images):
   `Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral`.
2. **Validation split is derived from `train/` only** (stratified, e.g. 80/20, seed 42)
   into `data/processed/`. The **test set is never used** for training, tuning, or
   ablation model selection — it is touched once by `scripts/evaluate_final.py`.
3. The single source of truth for label order is `CLASSES` in `src/data.py`
   (Angry=0 … Neutral=6). Training, evaluation, and the webcam overlay must all use it —
   do **not** rely on `ImageFolder` alphabetical order (it swaps Neutral/Sad/Surprise).

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## How to run (once implemented)

```powershell
# Task 1 - baseline CNN
python scripts/train_baseline.py --config configs/baseline.yaml

# Task 2 - ablation study (each exp changes ONE variable vs baseline)
python scripts/run_ablation.py --configs configs/ablation/

# Final evaluation on the held-out test set (after selecting the best model)
python scripts/evaluate_final.py --config configs/final_model.yaml --checkpoint models/final_model.pth

# Task 3 - real-time webcam demonstration (final model)
python scripts/realtime_demo.py --config configs/final_model.yaml --checkpoint models/final_model.pth
```

Outputs: curves/confusion matrices → `results/figures/`, metrics tables → `results/metrics/`,
checkpoints → `models/`. Copy the figures used in the report into `report/figures/`.

## Submission checklist

- [ ] `report/` compiled PDF (3,000 words excl. references, appendices, Individual Contributions)
- [ ] Individual Contributions section + signed Generative AI Declaration appendix
- [ ] Source ZIP = this repo **without** `data/raw/` images, `.venv/`, caches or logs,
      but **with** `models/final_model.pth` so the webcam demo runs as submitted
- [ ] MP4 video (4–5 min): live webcam demo + implementation explanation + ablation results,
      all group members participating
- [ ] Code, report and video are consistent (same final model, same reported numbers)

> Predictions classify the *visible* facial expression in the image; they are not a
> definitive assessment of a person's emotional state.
