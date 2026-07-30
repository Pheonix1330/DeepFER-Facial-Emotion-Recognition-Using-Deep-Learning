"""
DeepFER - user-friendly application (Streamlit).

Run it with:
    D:\\myenv\\Scripts\\activate
    streamlit run app.py

Tabs:
    Live Camera   - webcam emotion recognition inside the browser
    Photo / Upload- take a snapshot or upload an image
    Performance   - accuracy, precision, recall, F1 and charts
    About         - what the project does, in simple English
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.predictor import EmotionPredictor
from src.utils import ensure_output_dirs

EMOTION_EMOJI = {
    "angry": "😠",
    "disgust": "🤢",
    "fear": "😨",
    "happy": "😄",
    "neutral": "😐",
    "sad": "😢",
    "surprise": "😲",
}

EMOTION_HEX = {
    "angry": "#dc2828",
    "disgust": "#28a028",
    "fear": "#c850b4",
    "happy": "#ffc828",
    "neutral": "#9aa0a6",
    "sad": "#2896dc",
    "surprise": "#00dcdc",
}


st.set_page_config(
    page_title="DeepFER - Facial Emotion Recognition",
    page_icon="🙂",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading the DeepFER model...")
def load_predictor(model_path: str | None, smoothing: int, prior_correction: float):
    return EmotionPredictor(
        model_path=model_path,
        smoothing_window=smoothing,
        prior_correction=prior_correction,
    )


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def draw_results(frame: np.ndarray, results: list[dict], threshold: float) -> np.ndarray:
    """Draw boxes and labels on a copy of the frame."""
    out = frame.copy()
    for result in results:
        x, y, w, h = result["box"]
        label = result["label"]
        conf = result["confidence"]
        hex_color = EMOTION_HEX.get(label, "#22c55e").lstrip("#")
        rgb = tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
        color = (rgb[2], rgb[1], rgb[0])  # BGR for OpenCV

        text = f"{label} {conf * 100:.0f}%" if conf >= threshold else "unsure"
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)

        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        ty = max(y, th + 12)
        cv2.rectangle(out, (x, ty - th - 10), (x + tw + 8, ty + base - 2), color, -1)
        cv2.putText(
            out, text, (x + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA
        )
    return out


def probability_frame(probabilities: dict) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "emotion": [f"{EMOTION_EMOJI.get(k, '')} {k}" for k in probabilities],
            "confidence": list(probabilities.values()),
        }
    )
    return df.sort_values("confidence", ascending=False).reset_index(drop=True)


def show_prediction_panel(result: dict) -> None:
    label = result["label"]
    conf = result["confidence"]
    st.markdown(
        f"<h2 style='margin-bottom:0'>{EMOTION_EMOJI.get(label, '')} {label.title()}</h2>"
        f"<p style='color:#888;margin-top:4px'>confidence {conf * 100:.1f}%</p>",
        unsafe_allow_html=True,
    )
    df = probability_frame(result["probabilities"])
    st.dataframe(
        df,
        hide_index=True,
        use_container_width=True,
        column_config={
            "confidence": st.column_config.ProgressColumn(
                "confidence", min_value=0.0, max_value=1.0, format="%.2f"
            )
        },
    )


# ---------------- Sidebar ----------------

st.sidebar.title("DeepFER")
st.sidebar.caption("Facial Emotion Recognition Using Deep Learning")

model_exists = config.BEST_MODEL_PATH.exists() or config.FINAL_MODEL_PATH.exists()
if not model_exists:
    st.sidebar.error("No trained model found.")
    st.title("DeepFER")
    st.warning(
        "There is no trained model yet.\n\n"
        "Train one first:\n\n"
        "```powershell\nD:\\myenv\\Scripts\\Activate.ps1\npython train.py\n```"
    )
    st.stop()

threshold = st.sidebar.slider("Confidence threshold", 0.0, 0.95, config.CONFIDENCE_THRESHOLD, 0.05)
smoothing = st.sidebar.slider("Frame smoothing", 1, 15, config.SMOOTHING_WINDOW)
prior_correction = st.sidebar.slider(
    "Balance correction",
    0.0,
    1.0,
    config.PRIOR_CORRECTION,
    0.05,
    help="Raise this if the app keeps saying 'neutral'. It reduces the pull "
    "toward emotions that are common in the training data.",
)

predictor = load_predictor(None, smoothing, prior_correction)
predictor.smoothing_window = smoothing
predictor.prior_correction = prior_correction

meta = predictor.metadata
st.sidebar.divider()
st.sidebar.markdown("**Model details**")
st.sidebar.write(
    {
        "type": meta.get("model_type", "?"),
        "input": f"{meta['img_size'][0]}x{meta['img_size'][1]} {meta['color_mode']}",
        "balanced classes": meta.get("class_weights_used", False),
        "file": Path(predictor.model_path).name,
    }
)

tab_live, tab_photo, tab_perf, tab_about = st.tabs(
    ["Live Camera", "Photo / Upload", "Performance", "About"]
)


# ---------------- Live camera ----------------

with tab_live:
    st.subheader("Live webcam emotion recognition")
    col_left, col_right = st.columns([3, 2])

    with col_left:
        camera_index = st.number_input("Camera index", 0, 5, config.CAMERA_INDEX, 1)
        run = st.checkbox("Start camera", value=False)
        video_slot = st.empty()
        status_slot = st.empty()

    with col_right:
        st.markdown("**Current reading**")
        panel_slot = st.empty()
        st.info(
            "Tips for better results:\n\n"
            "- Face the light, avoid a bright window behind you\n"
            "- Keep your whole face inside the box\n"
            "- Hold the expression for about a second (frames are averaged)\n"
            "- Raise **Balance correction** in the sidebar if it keeps saying neutral"
        )
        if st.button("Open full-screen OpenCV window"):
            subprocess.Popen([sys.executable, str(ROOT / "realtime_app.py")], cwd=str(ROOT))
            st.success("Opened a separate camera window. Press 'q' there to close it.")

    if run:
        cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(camera_index))

        if not cap.isOpened():
            status_slot.error(f"Could not open camera {camera_index}.")
        else:
            predictor.reset_smoothing()
            try:
                while run:
                    ok, frame = cap.read()
                    if not ok:
                        status_slot.error("Lost the camera feed.")
                        break

                    frame = cv2.flip(frame, 1)
                    results = predictor.predict_frame(frame, smooth=True)
                    annotated = draw_results(frame, results, threshold)
                    video_slot.image(bgr_to_rgb(annotated), channels="RGB", use_container_width=True)

                    if results:
                        with panel_slot.container():
                            show_prediction_panel(results[0])
                        status_slot.success(f"Faces detected: {len(results)}")
                    else:
                        panel_slot.empty()
                        status_slot.warning("No face detected - move closer or add light.")

                    time.sleep(0.03)
            finally:
                cap.release()
    else:
        status_slot.info("Tick **Start camera** to begin.")


# ---------------- Photo / upload ----------------

with tab_photo:
    st.subheader("Analyse a photo")
    source = st.radio("Image source", ["Upload a file", "Take a snapshot"], horizontal=True)

    image_bytes = None
    if source == "Upload a file":
        uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp"])
        if uploaded is not None:
            image_bytes = uploaded.getvalue()
    else:
        snap = st.camera_input("Take a photo")
        if snap is not None:
            image_bytes = snap.getvalue()

    if image_bytes:
        buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

        if frame is None:
            st.error("Could not read that image.")
        else:
            results = predictor.predict_frame(frame, smooth=False)
            col_img, col_res = st.columns([3, 2])

            with col_img:
                st.image(
                    bgr_to_rgb(draw_results(frame, results, threshold)),
                    use_container_width=True,
                )

            with col_res:
                if not results:
                    st.warning(
                        "No face found. Try a clearer, front-facing photo where "
                        "the face is reasonably large."
                    )
                else:
                    for i, result in enumerate(results):
                        if i > 0:
                            st.divider()
                            st.caption(f"Face {i + 1}")
                        show_prediction_panel(result)

            if results:
                ensure_output_dirs()
                if st.button("Save this result"):
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    out_img = config.OUTPUTS_DIR / f"prediction_{stamp}.jpg"
                    cv2.imwrite(str(out_img), draw_results(frame, results, threshold))
                    st.success(f"Saved to {out_img}")


# ---------------- Performance ----------------

with tab_perf:
    st.subheader("Model performance on the test set")

    if not config.METRICS_PATH.exists():
        st.info("Run `python evaluate.py` to generate the metrics.")
    else:
        with open(config.METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
        c2.metric("Precision (macro)", f"{metrics['precision_macro'] * 100:.1f}%")
        c3.metric("Recall (macro)", f"{metrics['recall_macro'] * 100:.1f}%")
        c4.metric("F1-score (macro)", f"{metrics['f1_macro'] * 100:.1f}%")

        report = metrics.get("classification_report", {})
        rows = [
            {
                "emotion": f"{EMOTION_EMOJI.get(label, '')} {label}",
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "f1-score": report[label]["f1-score"],
                "images": int(report[label]["support"]),
            }
            for label in config.EMOTION_LABELS
            if label in report
        ]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

        col_a, col_b = st.columns(2)
        if config.CONFUSION_MATRIX_PATH.exists():
            col_a.image(
                str(config.CONFUSION_MATRIX_PATH),
                caption="Confusion matrix",
                use_container_width=True,
            )
        if config.TRAINING_CURVES_PATH.exists():
            col_b.image(
                str(config.TRAINING_CURVES_PATH),
                caption="Training curves",
                use_container_width=True,
            )


# ---------------- About ----------------

with tab_about:
    st.subheader("What is DeepFER?")
    st.markdown(
        """
DeepFER looks at a face and predicts one of **seven emotions**:
angry, disgust, fear, happy, neutral, sad and surprise.

**How it works, step by step**

1. Face images are loaded from `images/archive-3`, sorted into one folder per emotion.
2. During training the images are randomly rotated, zoomed and flipped so the model
   sees more variety and does not memorise a single look.
3. A Convolutional Neural Network learns the patterns of eyes, eyebrows and mouth
   that belong to each emotion. Rare emotions such as *disgust* are given extra
   weight so they are not ignored.
4. The trained model is checked on unseen test images using accuracy, precision,
   recall and F1-score.
5. In this app, OpenCV finds the face in your camera frame, the face is cut out and
   prepared exactly like a training image, and the model predicts the emotion.
6. Several frames are averaged so the label stays steady instead of flickering.

**Why the live camera can look wrong**

The training photos are tight, front-facing, grayscale face crops. A webcam picture
is wider, in colour and often badly lit. This app fixes that by cropping tightly,
converting to grayscale, and evening out the contrast before predicting.
        """
    )
    st.caption("Domain: Deep Learning for Computer Vision")
