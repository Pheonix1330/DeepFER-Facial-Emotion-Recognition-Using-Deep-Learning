"""
One single place that defines how a face image is prepared.

Training (src/data_loader.py) and live prediction (src/predictor.py) both
call these functions, so a webcam face is processed exactly like a
training image. Mismatch here is the most common reason a model works on
the test set but predicts the same emotion for everything on a webcam.
"""

from __future__ import annotations

import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def apply_clahe(img: np.ndarray) -> np.ndarray:
    """
    Even out contrast (dark rooms, side lighting, bright windows).
    Accepts a HxW, HxWx1 or HxWx3 array with values 0..255.
    """
    arr = np.clip(img, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return _CLAHE.apply(arr).astype("float32")

    if arr.shape[-1] == 1:
        out = _CLAHE.apply(arr[:, :, 0])
        return out[:, :, np.newaxis].astype("float32")

    # Colour: equalize brightness only, keep the colours unchanged.
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = _CLAHE.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype("float32")


def scale_pixels(img: np.ndarray, preprocessing: str) -> np.ndarray:
    """Scale pixels the way the chosen model expects."""
    if preprocessing == "mobilenet":
        return mobilenet_preprocess(img.astype("float32"))
    return img.astype("float32") / 255.0


def make_preprocessing_function(preprocessing: str, use_clahe: bool):
    """
    Build the function handed to Keras ImageDataGenerator.

    Note: Keras runs this BEFORE its own `rescale`, so this function only
    does CLAHE for the "rescale" path and full scaling for MobileNet.
    """
    if preprocessing == "mobilenet":
        if use_clahe:
            return lambda img: mobilenet_preprocess(apply_clahe(img))
        return mobilenet_preprocess

    if use_clahe:
        return apply_clahe
    return None


def prepare_face(face_bgr: np.ndarray, spec: dict, use_clahe: bool = True) -> np.ndarray:
    """
    Turn a cropped webcam face (BGR from OpenCV) into a model-ready batch.
    Returns an array shaped (1, H, W, C).
    """
    img_size = tuple(spec["img_size"])
    color_mode = spec["color_mode"]

    if color_mode == "grayscale":
        img = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, img_size, interpolation=cv2.INTER_AREA)
        img = img[:, :, np.newaxis].astype("float32")
    else:
        img = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, img_size, interpolation=cv2.INTER_AREA)
        img = img.astype("float32")

    if use_clahe:
        img = apply_clahe(img)

    img = scale_pixels(img, spec["preprocessing"])
    return np.expand_dims(img, axis=0)


def crop_face(frame: np.ndarray, box: tuple[int, int, int, int], margin: float = 0.0) -> np.ndarray:
    """
    Cut the face out of a frame. A small negative margin tightens the box,
    because Haar boxes are looser than the dataset's face crops.
    """
    x, y, w, h = box
    pad_x = int(margin * w)
    pad_y = int(margin * h)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(frame.shape[1], x + w + pad_x)
    y2 = min(frame.shape[0], y + h + pad_y)

    if x2 <= x1 or y2 <= y1:
        return frame[y : y + h, x : x + w]
    return frame[y1:y2, x1:x2]
