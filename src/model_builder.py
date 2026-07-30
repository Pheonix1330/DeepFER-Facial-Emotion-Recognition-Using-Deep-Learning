"""
Model builders for DeepFER.

- cnn: a custom Convolutional Neural Network built for 48x48 grayscale faces
- mobilenet: Transfer Learning with MobileNetV2 (96x96 RGB, fine-tuned)
"""

from __future__ import annotations

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam

import config


def _conv_block(x, filters: int, dropout: float):
    """Two conv layers + pooling. This is the repeating unit of the CNN."""
    for _ in range(2):
        x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(dropout)(x)
    return x


def build_custom_cnn(input_shape=(48, 48, 1), num_classes: int = config.NUM_CLASSES):
    """
    VGG-style CNN tailored for facial emotion recognition.
    Early layers learn edges, deeper layers learn eyes / mouth / brow shapes.
    """
    inputs = layers.Input(shape=input_shape)
    x = _conv_block(inputs, 64, 0.25)
    x = _conv_block(x, 128, 0.30)
    x = _conv_block(x, 256, 0.35)
    x = _conv_block(x, 512, 0.40)

    x = layers.Flatten()(x)
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs, outputs, name="deepfer_custom_cnn")


def build_mobilenet_transfer(
    input_shape=(96, 96, 3),
    num_classes: int = config.NUM_CLASSES,
    fine_tune: bool = False,
):
    """
    Transfer Learning:
    1) Start from MobileNetV2 weights learned on ImageNet
    2) Train a new emotion head while the base is frozen
    3) Fine-tune the last layers so the features suit faces
    """
    base = MobileNetV2(input_shape=input_shape, include_top=False, weights="imagenet")
    set_base_trainable(base, fine_tune)

    inputs = layers.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs, outputs, name="deepfer_mobilenet")


def set_base_trainable(base, fine_tune: bool, unfreeze_last: int = 50) -> None:
    """Freeze the whole base, or unfreeze only its last few layers."""
    base.trainable = fine_tune
    if fine_tune:
        for layer in base.layers[:-unfreeze_last]:
            layer.trainable = False
        # BatchNorm layers stay frozen or fine-tuning becomes unstable.
        for layer in base.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False


def compile_model(model, learning_rate: float):
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model(model_type: str | None = None, fine_tune: bool = False):
    """Build and compile the chosen model."""
    model_type = (model_type or config.MODEL_TYPE).lower()
    spec = config.get_input_spec(model_type)
    input_shape = (*spec["img_size"], spec["channels"])

    if model_type == "cnn":
        model = build_custom_cnn(input_shape=input_shape)
        lr = config.LEARNING_RATE
    elif model_type == "mobilenet":
        model = build_mobilenet_transfer(input_shape=input_shape, fine_tune=fine_tune)
        lr = config.FINE_TUNE_LEARNING_RATE if fine_tune else config.TRANSFER_LEARNING_RATE
    else:
        raise ValueError("MODEL_TYPE must be 'cnn' or 'mobilenet'")

    return compile_model(model, lr)
