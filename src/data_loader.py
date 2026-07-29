"""
Load FER images and apply data augmentation (rotation, scaling, flipping).
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import config


def build_datagens():
    """
    Training uses augmentation so the model sees more variety.
    Validation / test only rescale pixels (no random changes).
    """
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,  # rotation
        zoom_range=0.15,  # scaling-like effect
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,  # flipping
        fill_mode="nearest",
        validation_split=config.VALIDATION_SPLIT,
    )

    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    return train_datagen, test_datagen


def create_datasets():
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

    train_datagen, test_datagen = build_datagens()
    color_mode = "rgb"
    target_size = config.IMG_SIZE

    train_gen = train_datagen.flow_from_directory(
        config.TRAIN_DIR,
        target_size=target_size,
        color_mode=color_mode,
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
        seed=config.SEED,
        subset="training",
        classes=config.EMOTION_LABELS,
    )

    val_gen = train_datagen.flow_from_directory(
        config.TRAIN_DIR,
        target_size=target_size,
        color_mode=color_mode,
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
        seed=config.SEED,
        subset="validation",
        classes=config.EMOTION_LABELS,
    )

    test_gen = test_datagen.flow_from_directory(
        config.TEST_DIR,
        target_size=target_size,
        color_mode=color_mode,
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
        classes=config.EMOTION_LABELS,
    )

    return train_gen, val_gen, test_gen


def configure_gpu_memory_growth():
    """Avoid TensorFlow grabbing all GPU memory at once (if a GPU exists)."""
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass
