# Dataset placement — read this before training anything

## Source

Use **only** the FER2013 `train` and `test` folders provided on DLE for this
assessment (48×48-pixel grayscale images, 7 expression categories).
Do not download a different copy/split from the internet.

## Required layout in this repo

Copy the DLE folders so the tree is **exactly**:

```
data/
├── raw/
│   ├── train/
│   │   ├── Angry/     <images>
│   │   ├── Disgust/   <images>
│   │   ├── Fear/      <images>
│   │   ├── Happy/     <images>
│   │   ├── Sad/       <images>
│   │   ├── Surprise/  <images>
│   │   └── Neutral/   <images>
│   └── test/
│       ├── Angry/     <images>
│       ├── Disgust/   <images>
│       ├── Fear/      <images>
│       ├── Happy/     <images>
│       ├── Sad/       <images>
│       ├── Surprise/  <images>
│       └── Neutral/   <images>
└── processed/         # generated split (do not copy data here by hand)
```

- Folder names are case-sensitive in config/code (`Angry`, not `angry`).
  If the DLE folders use different casing, rename them to match above.
- Images in `raw/` are **git-ignored** (`.gitignore`): they are provided via
  DLE and must not be committed. The `.gitkeep` files only preserve the
  empty folder structure.

## Partitions — the leakage rule (Task 1/2)

| Partition | Derived from | Used for |
|-----------|--------------|----------|
| train | `data/raw/train` (subset) | Model fitting |
| validation | `data/raw/train` (held-out subset) | Model selection, ablation comparison (Task 2) |
| test | `data/raw/test` (the whole provided test folder) | **Final evaluation only** (`scripts/evaluate_final.py`) |

Rules:

1. Create the train/validation split (e.g. stratified 80/20, seed `42`) from
   the **training folder only**. The pipeline writes it to `data/processed/`
   (`data/processed/train/`, `data/processed/val/`). Never augment val/test.
2. The **test set stays completely separate** from training and model
   development: no training, no tuning, no ablation decisions based on it.
3. The same fixed validation split is reused for the baseline and every
   ablation experiment, so Task 2 comparisons are controlled.
4. Class distribution of each partition is reported in the report / EDA
   notebook (`notebooks/01_eda.ipynb`) — count the images under `data/raw/`
   and record the numbers; class weights (exp3) are computed from the
   training partition only.

## Label order

`src/data.py: CLASSES = [Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral]`
(indices 0–6) is the single mapping used by training, evaluation and the
webcam overlay. Do not let a data loader silently reorder classes
(e.g. `ImageFolder` alphabetical order swaps Neutral/Sad/Surprise).
