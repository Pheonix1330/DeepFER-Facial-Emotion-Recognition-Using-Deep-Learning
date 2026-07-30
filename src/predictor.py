"""
Shared prediction engine used by the webcam app and the Streamlit app.

It loads the trained model together with the metadata written during
training, so the live image pipeline always matches the training pipeline.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np

import config
from src.preprocessing import crop_face, prepare_face


class FaceDetector:
    """OpenCV Haar face detector with settings tuned for webcam frames."""

    def __init__(self):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)
        if self.detector.empty():
            raise RuntimeError("Could not load the OpenCV Haar face detector.")

    def detect(self, frame_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(80, 80),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        return [tuple(int(v) for v in face) for face in faces]


class EmotionPredictor:
    """Loads the model once, then classifies faces."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        smoothing_window: int | None = None,
        prior_correction: float | None = None,
    ):
        from tensorflow.keras.models import load_model

        self.model_path = self._resolve_model_path(model_path)
        self.metadata = self._load_metadata()
        self.labels = self.metadata["labels"]
        self.spec = {
            "img_size": tuple(self.metadata["img_size"]),
            "color_mode": self.metadata["color_mode"],
            "channels": self.metadata["channels"],
            "preprocessing": self.metadata["preprocessing"],
        }
        self.use_clahe = bool(self.metadata.get("use_clahe", True))

        self.model = load_model(self.model_path)
        self.detector = FaceDetector()

        window = config.SMOOTHING_WINDOW if smoothing_window is None else smoothing_window
        self.smoothing_window = max(1, int(window))
        self._history: deque[np.ndarray] = deque(maxlen=self.smoothing_window)

        self.prior_correction = (
            config.PRIOR_CORRECTION if prior_correction is None else float(prior_correction)
        )
        self._priors = self._compute_priors()

    # ----- setup helpers -----

    @staticmethod
    def _resolve_model_path(model_path) -> Path:
        candidates = [Path(model_path)] if model_path else []
        candidates += [config.BEST_MODEL_PATH, config.FINAL_MODEL_PATH]
        for path in candidates:
            if path and Path(path).exists():
                return Path(path)
        raise FileNotFoundError(
            "No trained model found. Train one first with:  python train.py"
        )

    def _load_metadata(self) -> dict:
        if config.METADATA_PATH.exists():
            with open(config.METADATA_PATH, "r", encoding="utf-8") as f:
                return json.load(f)

        # Older models have no metadata file: fall back to config defaults.
        spec = config.get_input_spec()
        return {
            "model_type": config.MODEL_TYPE,
            "img_size": list(spec["img_size"]),
            "color_mode": spec["color_mode"],
            "channels": spec["channels"],
            "preprocessing": spec["preprocessing"],
            "use_clahe": config.USE_CLAHE,
            "labels": config.EMOTION_LABELS,
        }

    def _compute_priors(self) -> np.ndarray | None:
        counts = self.metadata.get("class_counts")
        if not counts:
            return None
        priors = np.asarray(counts, dtype="float64")
        if priors.sum() <= 0:
            return None
        return priors / priors.sum()

    # ----- prediction -----

    def reset_smoothing(self) -> None:
        self._history.clear()

    def _apply_prior_correction(self, probs: np.ndarray) -> np.ndarray:
        """
        Optionally reduce the model's pull toward common emotions
        (happy / neutral) by dividing out the dataset class balance.
        """
        if self._priors is None or self.prior_correction <= 0:
            return probs
        adjusted = probs / np.power(self._priors, self.prior_correction)
        total = adjusted.sum()
        return adjusted / total if total > 0 else probs

    def predict_face(self, face_bgr: np.ndarray, smooth: bool = False) -> dict:
        """Classify one cropped face image (BGR)."""
        batch = prepare_face(face_bgr, self.spec, use_clahe=self.use_clahe)
        probs = self.model.predict(batch, verbose=0)[0].astype("float64")
        probs = self._apply_prior_correction(probs)

        if smooth:
            self._history.append(probs)
            probs = np.mean(self._history, axis=0)

        idx = int(np.argmax(probs))
        return {
            "label": self.labels[idx],
            "confidence": float(probs[idx]),
            "probabilities": {label: float(p) for label, p in zip(self.labels, probs)},
        }

    def predict_frame(self, frame_bgr: np.ndarray, smooth: bool = True) -> list[dict]:
        """
        Find every face in a frame and classify it.
        Only the largest face uses smoothing, since that is the main subject.
        """
        faces = self.detector.detect(frame_bgr)
        if not faces:
            self.reset_smoothing()
            return []

        faces = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)
        results = []
        for i, box in enumerate(faces):
            face = crop_face(frame_bgr, box, margin=config.FACE_CROP_MARGIN)
            if face.size == 0:
                continue
            result = self.predict_face(face, smooth=smooth and i == 0)
            result["box"] = box
            results.append(result)
        return results

    def predict_image_file(self, path: str | Path) -> list[dict]:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Could not read image: {path}")
        return self.predict_frame(frame, smooth=False)
