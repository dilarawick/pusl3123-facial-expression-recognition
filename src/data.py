"""Data pipeline (Task 1): loading, preprocessing, splits, augmentation.

Responsibilities (TODO - implement):
  1. Load FER2013 images from data/raw/train and data/raw/test (48x48 grayscale).
  2. Create a stratified train/val split FROM the training folder only
     (default 80/20, seed 42) into data/processed/. The test folder is never
     used here.
  3. Preprocessing: grayscale, resize to 48x48, scale to tensors in [0, 1]
     (apply the SAME normalisation at webcam inference time - see webcam.py).
  4. Optional training-only augmentation (Task 2, exp2): horizontal flip,
     small rotation/zoom/translation. Never augment validation/test images.
  5. Compute per-class counts / class weights from the TRAINING split only
     (Task 2, exp3).

LABEL ORDER - SINGLE SOURCE OF TRUTH:
``CLASSES`` below defines index -> label for training, evaluation AND the
webcam overlay. Do NOT rely on torchvision ImageFolder alphabetical order
(it yields Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise, which swaps
Neutral/Sad/Surprise relative to this list).
"""

# FER2013 order used throughout the project: index 0..6.
CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(CLASSES)

# TODO: Dataset/DataLoader factory functions (train/val/test), split helper,
#       augmentation builder, and class-weight helper belong here.
