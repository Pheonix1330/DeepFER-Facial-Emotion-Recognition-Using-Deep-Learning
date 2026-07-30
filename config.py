"""
DeepFER project settings.
Paths point to the local FER image folders (images/archive-3).
"""

from pathlib import Path

# Project root (this folder)
ROOT_DIR = Path(__file__).resolve().parent

# Dataset (from your screenshots)
DATA_DIR = ROOT_DIR / "images" / "archive-3"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

# Where trained models and plots are saved
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

# Seven emotion classes (folder names must match)
EMOTION_LABELS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]
NUM_CLASSES = len(EMOTION_LABELS)

# Model choice: "cnn" (custom CNN, best for this 48x48 dataset)
#               "mobilenet" (transfer learning, needs 96x96 RGB)
MODEL_TYPE = "cnn"

# Each model needs its own input format. The webcam app reads this same
# spec back from models/deepfer_metadata.json so training and live
# prediction always preprocess images in exactly the same way.
INPUT_SPECS = {
    "cnn": {
        "img_size": (48, 48),
        "color_mode": "grayscale",
        "channels": 1,
        "preprocessing": "rescale",  # pixels -> 0..1
    },
    "mobilenet": {
        "img_size": (96, 96),
        "color_mode": "rgb",
        "channels": 3,
        "preprocessing": "mobilenet",  # pixels -> -1..1
    },
}

# Training settings
BATCH_SIZE = 64
EPOCHS = 60
LEARNING_RATE = 1e-3  # used by the custom CNN
TRANSFER_LEARNING_RATE = 1e-3  # head-only phase for MobileNet
FINE_TUNE_LEARNING_RATE = 1e-5  # unfrozen phase for MobileNet
FINE_TUNE_EPOCHS = 20
VALIDATION_SPLIT = 0.15
SEED = 42

# Rare classes (like disgust, 436 images) are boosted so the model
# does not simply predict the common emotions.
USE_CLASS_WEIGHTS = True

# Saved files
BEST_MODEL_PATH = MODELS_DIR / "deepfer_best.keras"
FINAL_MODEL_PATH = MODELS_DIR / "deepfer_final.keras"
METADATA_PATH = MODELS_DIR / "deepfer_metadata.json"
HISTORY_PATH = OUTPUTS_DIR / "training_history.json"
METRICS_PATH = OUTPUTS_DIR / "evaluation_metrics.json"
CONFUSION_MATRIX_PATH = OUTPUTS_DIR / "confusion_matrix.png"
TRAINING_CURVES_PATH = OUTPUTS_DIR / "training_curves.png"

# ----- Real-time / application settings -----
CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.35

# Average the last N frames so the label does not flicker.
SMOOTHING_WINDOW = 7

# Haar boxes are looser than the dataset crops. A small negative pad
# tightens the crop so a webcam face looks like a training face.
FACE_CROP_MARGIN = -0.05

# Improves contrast on dim webcams (helps a lot indoors).
USE_CLAHE = True

# Extra live tweak if the model still leans toward common emotions.
# Training already balances classes, so this stays off by default.
# 0.0 = raw model output, 1.0 = fully divide by class priors.
PRIOR_CORRECTION = 0.0


def get_input_spec(model_type: str | None = None) -> dict:
    """Return image size / color mode / preprocessing for a model type."""
    model_type = (model_type or MODEL_TYPE).lower()
    if model_type not in INPUT_SPECS:
        raise ValueError(f"Unknown model type: {model_type}")
    return INPUT_SPECS[model_type]
