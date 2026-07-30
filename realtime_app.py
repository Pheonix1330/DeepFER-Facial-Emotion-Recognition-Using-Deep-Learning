"""
Real-time Facial Emotion Recognition (OpenCV webcam window).

Usage:
    python realtime_app.py
    python realtime_app.py --camera 1
    python realtime_app.py --prior-correction 0.5

Controls:
    q - quit
    s - save a screenshot into outputs/
    b - show / hide the probability bars
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.data_loader import configure_gpu_memory_growth
from src.predictor import EmotionPredictor
from src.utils import ensure_output_dirs

# Display colours (BGR) per emotion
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
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--threshold", type=float, default=config.CONFIDENCE_THRESHOLD)
    parser.add_argument("--smoothing", type=int, default=config.SMOOTHING_WINDOW)
    parser.add_argument("--prior-correction", type=float, default=config.PRIOR_CORRECTION)
    return parser.parse_args()


def draw_label(frame, text, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.7, 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    y = max(y, th + 12)
    cv2.rectangle(frame, (x, y - th - 10), (x + tw + 8, y + baseline - 2), color, -1)
    cv2.putText(frame, text, (x + 4, y - 4), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def draw_probability_bars(frame, probabilities):
    """Small bar chart so you can see the model's full opinion, not just the top pick."""
    x0, y0 = 12, 60
    bar_w, bar_h, gap = 160, 16, 6

    for i, (label, prob) in enumerate(probabilities.items()):
        y = y0 + i * (bar_h + gap)
        color = EMOTION_COLORS.get(label, (200, 200, 200))
        cv2.rectangle(frame, (x0 + 90, y), (x0 + 90 + bar_w, y + bar_h), (60, 60, 60), -1)
        cv2.rectangle(
            frame,
            (x0 + 90, y),
            (x0 + 90 + int(bar_w * prob), y + bar_h),
            color,
            -1,
        )
        cv2.putText(
            frame,
            f"{label:<8}",
            (x0, y + bar_h - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"{prob * 100:4.1f}%",
            (x0 + 96 + bar_w, y + bar_h - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def main():
    args = parse_args()
    ensure_output_dirs()
    configure_gpu_memory_growth()

    predictor = EmotionPredictor(
        model_path=args.model_path,
        smoothing_window=args.smoothing,
        prior_correction=args.prior_correction,
    )
    print(f"Loaded model: {predictor.model_path}")
    print(f"Input: {predictor.spec['img_size']} {predictor.spec['color_mode']}")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("Running. Press 'q' to quit, 's' to save a frame, 'b' to toggle bars.")
    show_bars = True
    prev_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read a frame from the camera.")
            break

        frame = cv2.flip(frame, 1)  # mirror view feels natural
        results = predictor.predict_frame(frame, smooth=True)

        for i, result in enumerate(results):
            x, y, w, h = result["box"]
            label = result["label"]
            conf = result["confidence"]
            color = EMOTION_COLORS.get(label, (0, 255, 0))

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            if conf >= args.threshold:
                draw_label(frame, f"{label} ({conf * 100:.1f}%)", x, y, color)
            else:
                draw_label(frame, f"unsure ({label})", x, y, (120, 120, 120))

            if show_bars and i == 0:
                draw_probability_bars(frame, result["probabilities"])

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        status = f"DeepFER | FPS: {fps:.1f} | faces: {len(results)}"
        cv2.putText(
            frame, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
        )
        if not results:
            cv2.putText(
                frame,
                "No face detected - move closer / add light",
                (12, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 200, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow("DeepFER - Facial Emotion Recognition", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b"):
            show_bars = not show_bars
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
