"""
Load FER images and apply data augmentation (rotation, scaling, flipping).

The preprocessing here must match src/predictor.py exactly, otherwise the
webcam app sees different-looking images than the model was trained on.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import config
from src.preprocessing import make_preprocessing_function


def build_datagens(model_type: str | None = None):
    """
    Training uses augmentation so the model sees more variety.
    Validation / test only scale pixels (no random changes).
    """
    spec = config.get_input_spec(model_type)
    preprocess_fn = make_preprocessing_function(spec["preprocessing"], config.USE_CLAHE)
    rescale = 1.0 / 255.0 if spec["preprocessing"] == "rescale" else None

    common = {
        "rescale": rescale,
        "preprocessing_function": preprocess_fn,
    }

    train_datagen = ImageDataGenerator(
        rotation_range=15,  # rotation
        zoom_range=0.15,  # scaling
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        horizontal_flip=True,  # flipping
        brightness_range=(0.8, 1.2),
        fill_mode="nearest",
        validation_split=config.VALIDATION_SPLIT,
        **common,
    )

    eval_datagen = ImageDataGenerator(
        validation_split=config.VALIDATION_SPLIT,
        **common,
    )

    test_datagen = ImageDataGenerator(**common)
    return train_datagen, eval_datagen, test_datagen


def compute_class_weights(generator) -> dict[int, float]:
    """
    Give rare emotions (for example disgust) a bigger say during training.
    Without this the model learns to answer 'happy' or 'neutral' too often.
    """
    counts = np.bincount(generator.classes, minlength=config.NUM_CLASSES).astype("float64")
    counts[counts == 0] = 1.0
    weights = counts.sum() / (len(counts) * counts)
    return {i: float(w) for i, w in enumerate(weights)}


def create_datasets(model_type: str | None = None, batch_size: int | None = None):
    """
    Create train / validation generators from TRAIN_DIR,
    and a test generator from TEST_DIR.
    """
    if not config.TRAIN_DIR.exists():
        raise FileNotFoundError(
            f"Training folder not found: {config.TRAIN_DIR}\n"
            "Expected: images/archive-3/train/<emotion>/"
        )
    if not config.TEST_DIR.exists():
        raise FileNotFoundError(
            f"Test folder not found: {config.TEST_DIR}\n"
            "Expected: images/archive-3/test/<emotion>/"
        )

    spec = config.get_input_spec(model_type)
    batch_size = batch_size or config.BATCH_SIZE
    train_datagen, eval_datagen, test_datagen = build_datagens(model_type)

    shared = {
        "target_size": spec["img_size"],
        "color_mode": spec["color_mode"],
        "batch_size": batch_size,
        "class_mode": "categorical",
        "classes": config.EMOTION_LABELS,
    }

    train_gen = train_datagen.flow_from_directory(
        config.TRAIN_DIR,
        shuffle=True,
        seed=config.SEED,
        subset="training",
        **shared,
    )

    # Validation must NOT be augmented, so it uses eval_datagen.
    val_gen = eval_datagen.flow_from_directory(
        config.TRAIN_DIR,
        shuffle=False,
        seed=config.SEED,
        subset="validation",
        **shared,
    )

    test_gen = test_datagen.flow_from_directory(
        config.TEST_DIR,
        shuffle=False,
        **shared,
    )

    return train_gen, val_gen, test_gen


def configure_gpu_memory_growth():
    """Avoid TensorFlow grabbing all GPU memory at once (if a GPU exists)."""
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass
