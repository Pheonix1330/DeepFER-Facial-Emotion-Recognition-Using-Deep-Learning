"""
Evaluate the trained DeepFER model on the test set.

Metrics: accuracy, precision, recall, F1-score (+ confusion matrix).

Usage:
    python evaluate.py
    python evaluate.py --model-path models/deepfer_best.keras
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report
from tensorflow.keras.models import load_model

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.data_loader import configure_gpu_memory_growth, create_datasets
from src.utils import (
    ensure_output_dirs,
    evaluate_predictions,
    plot_confusion_matrix,
    print_metrics_summary,
    save_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DeepFER model")
    parser.add_argument("--model-path", type=str, default=str(config.BEST_MODEL_PATH))
    parser.add_argument(
        "--model",
        choices=["cnn", "mobilenet"],
        default=None,
        help="Overrides the model type stored in models/deepfer_metadata.json",
    )
    return parser.parse_args()


def resolve_model_type(override: str | None) -> str:
    if override:
        return override
    if config.METADATA_PATH.exists():
        with open(config.METADATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("model_type", config.MODEL_TYPE)
    return config.MODEL_TYPE


def main():
    args = parse_args()
    ensure_output_dirs()
    configure_gpu_memory_growth()

    model_path = Path(args.model_path)
    if not model_path.exists():
        if config.FINAL_MODEL_PATH.exists():
            model_path = config.FINAL_MODEL_PATH
        else:
            raise FileNotFoundError(
                f"No trained model found at {args.model_path}.\n"
                "Train first with: python train.py"
            )

    model_type = resolve_model_type(args.model)
    print(f"Loading model: {model_path}  (type: {model_type})")
    model = load_model(model_path)

    _train_gen, _val_gen, test_gen = create_datasets(model_type=model_type)
    print("Running predictions on the test set...")

    probs = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(probs, axis=1)
    y_true = test_gen.classes

    metrics = evaluate_predictions(y_true, y_pred, labels=config.EMOTION_LABELS)
    print_metrics_summary(metrics)
    print(
        classification_report(
            y_true, y_pred, target_names=config.EMOTION_LABELS, zero_division=0
        )
    )

    plot_confusion_matrix(y_true, y_pred)
    save_json(metrics, config.METRICS_PATH)

    print(f"Metrics JSON:      {config.METRICS_PATH}")
    print(f"Confusion matrix:  {config.CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()
