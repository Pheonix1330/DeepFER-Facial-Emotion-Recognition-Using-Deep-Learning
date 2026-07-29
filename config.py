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

# Image / training settings
IMG_SIZE = (96, 96)  # good balance of speed and accuracy for real-time
BATCH_SIZE = 64
EPOCHS = 25
LEARNING_RATE = 1e-4
VALIDATION_SPLIT = 0.15
SEED = 42

# Model choice: "mobilenet" (transfer learning) or "cnn" (custom CNN)
MODEL_TYPE = "mobilenet"

# Saved model file name
BEST_MODEL_PATH = MODELS_DIR / "deepfer_best.keras"
FINAL_MODEL_PATH = MODELS_DIR / "deepfer_final.keras"
HISTORY_PATH = OUTPUTS_DIR / "training_history.json"
METRICS_PATH = OUTPUTS_DIR / "evaluation_metrics.json"
CONFUSION_MATRIX_PATH = OUTPUTS_DIR / "confusion_matrix.png"
TRAINING_CURVES_PATH = OUTPUTS_DIR / "training_curves.png"

# Real-time app
CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.40
