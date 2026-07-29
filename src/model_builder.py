"""
Model builders for DeepFER.

- mobilenet: Transfer Learning with MobileNetV2 (recommended)
- cnn: a custom Convolutional Neural Network from scratch
"""

from __future__ import annotations

from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam

import config


def build_custom_cnn(input_shape=(96, 96, 3), num_classes: int = config.NUM_CLASSES):
    """Small CNN designed for facial emotion classification."""
    weight_decay = regularizers.l2(1e-4)

    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same", kernel_regularizer=weight_decay),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same", kernel_regularizer=weight_decay),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same", kernel_regularizer=weight_decay),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same", kernel_regularizer=weight_decay),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same", kernel_regularizer=weight_decay),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.35),
            layers.Flatten(),
            layers.Dense(256, activation="relu", kernel_regularizer=weight_decay),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="deepfer_custom_cnn",
    )
    return model


def build_mobilenet_transfer(
    input_shape=(96, 96, 3),
    num_classes: int = config.NUM_CLASSES,
    trainable_base: bool = False,
):
    """
    Transfer Learning:
    1) Start from MobileNetV2 weights learned on ImageNet
    2) Freeze most of the base, train a new emotion head
    3) Later you can fine-tune by setting trainable_base=True
    """
    base = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base.trainable = trainable_base

    # If fine-tuning, only unlock the last few layers
    if trainable_base:
        for layer in base.layers[:-40]:
            layer.trainable = False

    inputs = layers.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="deepfer_mobilenet")
    return model


def build_model(model_type: str | None = None, fine_tune: bool = False):
    """Build and compile the chosen model."""
    model_type = (model_type or config.MODEL_TYPE).lower()
    input_shape = (*config.IMG_SIZE, 3)

    if model_type == "cnn":
        model = build_custom_cnn(input_shape=input_shape)
        lr = config.LEARNING_RATE
    elif model_type == "mobilenet":
        model = build_mobilenet_transfer(
            input_shape=input_shape,
            trainable_base=fine_tune,
        )
        lr = config.LEARNING_RATE if not fine_tune else config.LEARNING_RATE / 10.0
    else:
        raise ValueError("MODEL_TYPE must be 'mobilenet' or 'cnn'")

    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
