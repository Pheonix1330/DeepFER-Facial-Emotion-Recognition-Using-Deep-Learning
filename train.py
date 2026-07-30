"""
Train the DeepFER model.

Usage (with your myenv activated):
    python train.py
    python train.py --model mobilenet
    python train.py --epochs 40
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.data_loader import compute_class_weights, configure_gpu_memory_growth, create_datasets
from src.model_builder import build_model, compile_model, set_base_trainable
from src.utils import ensure_output_dirs, plot_training_curves, save_json


def parse_args():
    parser = argparse.ArgumentParser(description="Train DeepFER facial emotion model")
    parser.add_argument("--model", choices=["cnn", "mobilenet"], default=config.MODEL_TYPE)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument(
        "--fine-tune-epochs",
        type=int,
        default=config.FINE_TUNE_EPOCHS,
        help="Extra epochs with the MobileNet base unfrozen",
    )
    parser.add_argument(
        "--no-class-weights",
        action="store_true",
        help="Disable balancing of rare emotions (not recommended)",
    )
    return parser.parse_args()


def build_callbacks():
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

    return [
        ModelCheckpoint(
            filepath=str(config.BEST_MODEL_PATH),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-7,
            verbose=1,
        ),
    ]


def save_metadata(model_type: str, class_weights: dict | None, train_gen) -> None:
    """
    Store how this model was trained so the webcam app preprocesses
    images in exactly the same way.
    """
    import numpy as np

    spec = config.get_input_spec(model_type)
    counts = np.bincount(train_gen.classes, minlength=config.NUM_CLASSES).tolist()

    metadata = {
        "model_type": model_type,
        "img_size": list(spec["img_size"]),
        "color_mode": spec["color_mode"],
        "channels": spec["channels"],
        "preprocessing": spec["preprocessing"],
        "use_clahe": config.USE_CLAHE,
        "labels": config.EMOTION_LABELS,
        "class_counts": counts,
        "class_weights_used": class_weights is not None,
    }
    save_json(metadata, config.METADATA_PATH)


def merge_history(base: dict, extra) -> dict:
    for key, values in extra.history.items():
        base.setdefault(key, []).extend(float(v) for v in values)
    return base


def main():
    args = parse_args()
    ensure_output_dirs()
    configure_gpu_memory_growth()

    print("Loading datasets from:")
    print(f"  Train: {config.TRAIN_DIR}")
    print(f"  Test : {config.TEST_DIR}")

    train_gen, val_gen, _test_gen = create_datasets(
        model_type=args.model, batch_size=args.batch_size
    )

    class_weights = None
    if config.USE_CLASS_WEIGHTS and not args.no_class_weights:
        class_weights = compute_class_weights(train_gen)
        print("\nClass weights (higher = rarer emotion):")
        for idx, label in enumerate(config.EMOTION_LABELS):
            print(f"  {label:<9} {class_weights[idx]:.3f}")

    print(f"\nBuilding model: {args.model}")
    model = build_model(model_type=args.model)
    model.summary()

    callbacks = build_callbacks()
    print(f"\nStarting training for up to {args.epochs} epochs...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )
    hist = merge_history({}, history)

    # Phase 2: unfreeze part of MobileNet so its features adapt to faces.
    if args.model == "mobilenet" and args.fine_tune_epochs > 0:
        print("\nFine-tuning: unfreezing the last MobileNet layers...")
        base = next(layer for layer in model.layers if layer.name.startswith("mobilenetv2"))
        set_base_trainable(base, True)
        compile_model(model, config.FINE_TUNE_LEARNING_RATE)

        fine_history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=args.fine_tune_epochs,
            callbacks=build_callbacks(),
            class_weight=class_weights,
            verbose=1,
        )
        hist = merge_history(hist, fine_history)

    model.save(config.FINAL_MODEL_PATH)
    save_json(hist, config.HISTORY_PATH)
    plot_training_curves(hist)
    save_metadata(args.model, class_weights, train_gen)

    best_val = max(hist.get("val_accuracy", [0.0]))
    print(f"\nBest validation accuracy: {best_val:.4f}")
    print(f"Best model saved to: {config.BEST_MODEL_PATH}")
    print(f"Metadata saved to:   {config.METADATA_PATH}")
    print("\nNext step: python evaluate.py")


if __name__ == "__main__":
    main()
