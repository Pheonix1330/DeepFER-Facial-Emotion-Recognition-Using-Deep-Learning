"""
Train the DeepFER model.

Usage (with your myenv activated):
    python train.py
    python train.py --model cnn
    python train.py --epochs 15 --fine-tune
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as: python train.py
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.data_loader import configure_gpu_memory_growth, create_datasets
from src.model_builder import build_model
from src.utils import ensure_output_dirs, plot_training_curves, save_json


def parse_args():
    parser = argparse.ArgumentParser(description="Train DeepFER facial emotion model")
    parser.add_argument(
        "--model",
        choices=["mobilenet", "cnn"],
        default=config.MODEL_TYPE,
        help="Model type (default from config.py)",
    )
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="Unfreeze last MobileNet layers for fine-tuning",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_output_dirs()
    configure_gpu_memory_growth()

    print("Loading datasets from:")
    print(f"  Train: {config.TRAIN_DIR}")
    print(f"  Test : {config.TEST_DIR}")

    # Keep batch size in sync for generators
    config.BATCH_SIZE = args.batch_size
    train_gen, val_gen, _test_gen = create_datasets()

    print(f"\nBuilding model: {args.model} (fine_tune={args.fine_tune})")
    model = build_model(model_type=args.model, fine_tune=args.fine_tune)
    model.summary()

    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

    callbacks = [
        ModelCheckpoint(
            filepath=str(config.BEST_MODEL_PATH),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    print(f"\nStarting training for up to {args.epochs} epochs...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    # Save final model + history + curves
    model.save(config.FINAL_MODEL_PATH)
    hist = {k: [float(x) for x in v] for k, v in history.history.items()}
    save_json(hist, config.HISTORY_PATH)
    plot_training_curves(hist)

    print(f"\nBest model saved to: {config.BEST_MODEL_PATH}")
    print(f"Final model saved to: {config.FINAL_MODEL_PATH}")
    print(f"History saved to:     {config.HISTORY_PATH}")
    print(f"Curves saved to:      {config.TRAINING_CURVES_PATH}")
    print("\nNext step: python evaluate.py")


if __name__ == "__main__":
    main()
