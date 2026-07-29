"""
Real-time Facial Emotion Recognition app (webcam).

Detects faces with OpenCV Haar Cascade, then classifies emotion
with the trained DeepFER model.

Usage:
    python realtime_app.py
    python realtime_app.py --model-path models/deepfer_best.keras
    python realtime_app.py --camera 0

Controls:
    q  - quit
    s  - save a screenshot into outputs/
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.models import load_model

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.data_loader import configure_gpu_memory_growth
from src.utils import ensure_output_dirs


# Friendly display colors (BGR) per emotion
EMOTION_COLORS = {
    "angry": (40, 40, 220),
    "disgust": (40, 160, 40),
    "fear": (180, 80, 200),
    "happy": (40, 200, 255),
    "neutral": (180, 180, 180),
    "sad": (220, 160, 40),
    "surprise": (0, 220, 220),
}


def parse_args():
    parser = argparse.ArgumentParser(description="DeepFER real-time webcam app")
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(config.BEST_MODEL_PATH),
    )
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    parser.add_argument(
        "--threshold",
        type=float,
        default=config.CONFIDENCE_THRESHOLD,
        help="Minimum confidence to show an emotion label",
    )
    return parser.parse_args()


def load_face_detector():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError("Could not load OpenCV Haar face detector.")
    return detector


def preprocess_face(face_bgr: np.ndarray) -> np.ndarray:
    """Resize / normalize a face crop for the Keras model."""
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_rgb = cv2.resize(face_rgb, config.IMG_SIZE)
    face_rgb = face_rgb.astype("float32") / 255.0
    return np.expand_dims(face_rgb, axis=0)


def draw_label(frame, text, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.7
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(frame, (x, y - th - 10), (x + tw + 8, y + baseline - 2), color, -1)
    cv2.putText(frame, text, (x + 4, y - 4), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)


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
                f"No trained model at {args.model_path}.\n"
                "Train first: python train.py"
            )

    print(f"Loading model: {model_path}")
    model = load_model(model_path)
    detector = load_face_detector()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    print("DeepFER real-time app started. Press 'q' to quit, 's' to save a frame.")
    prev_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from camera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(60, 60),
        )

        for (x, y, w, h) in faces:
            # Slight padding around the face box
            pad = int(0.08 * w)
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(frame.shape[1], x + w + pad)
            y2 = min(frame.shape[0], y + h + pad)
            face = frame[y1:y2, x1:x2]

            if face.size == 0:
                continue

            probs = model.predict(preprocess_face(face), verbose=0)[0]
            idx = int(np.argmax(probs))
            conf = float(probs[idx])
            label = config.EMOTION_LABELS[idx]
            color = EMOTION_COLORS.get(label, (0, 255, 0))

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            if conf >= args.threshold:
                draw_label(frame, f"{label} ({conf * 100:.1f}%)", x1, y1, color)
            else:
                draw_label(frame, "uncertain", x1, y1, (120, 120, 120))

        # FPS overlay
        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        cv2.putText(
            frame,
            f"DeepFER | FPS: {fps:.1f}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("DeepFER - Facial Emotion Recognition", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out = config.OUTPUTS_DIR / f"realtime_capture_{stamp}.jpg"
            cv2.imwrite(str(out), frame)
            print(f"Saved screenshot: {out}")

    cap.release()
    cv2.destroyAllWindows()
    print("Closed.")


if __name__ == "__main__":
    main()
