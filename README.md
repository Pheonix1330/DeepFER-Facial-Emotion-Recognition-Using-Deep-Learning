# DeepFER: Facial Emotion Recognition Using Deep Learning

**Domain:** Deep Learning for Computer Vision

DeepFER reads a face from an image or a live webcam and predicts one of **seven emotions**:
angry, disgust, fear, happy, neutral, sad, surprise.

This project uses **Convolutional Neural Networks (CNNs)** and **Transfer Learning**.
It does **not** use a local `.venv`. Use your existing environment **`D:\myenv`**.

---

## Dataset path

```text
images/archive-3/
  train/   angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
  test/    angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
```

Full path: `D:\DeepFER Facial Emotion Recognition Using Deep Learning\images\archive-3`

| Split | angry | disgust | fear | happy | neutral | sad | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 3995 | 436 | 4097 | 7215 | 4965 | 4830 | 3171 |
| test | 958 | 111 | 1024 | 1774 | 1233 | 1247 | 831 |

---

## Project structure

```text
DeepFER Facial Emotion Recognition Using Deep Learning/
├── app.py                 # main application (Streamlit user interface)
├── realtime_app.py        # full-screen OpenCV webcam window
├── train.py               # train the model
├── evaluate.py            # accuracy / precision / recall / F1
├── config.py              # paths and settings
├── requirements.txt       # package list (for reference only)
├── images/archive-3/      # your dataset
├── models/                # saved model + deepfer_metadata.json
├── outputs/               # plots, metrics, screenshots
├── src/
│   ├── preprocessing.py   # ONE shared image pipeline (train == live)
│   ├── data_loader.py     # loading + augmentation + class weights
│   ├── model_builder.py   # custom CNN + MobileNetV2 transfer learning
│   ├── predictor.py       # face detection + prediction + smoothing
│   └── utils.py           # metrics and charts
└── docs/
    ├── HOW_THE_PROJECT_WORKS.md
    └── PROJECT_REPORT.md
```

---

## How to run (with myenv)

```powershell
D:\myenv\Scripts\Activate.ps1
cd "D:\DeepFER Facial Emotion Recognition Using Deep Learning"
```

### 1) Train

```powershell
python train.py                    # custom CNN (default, best here)
python train.py --model mobilenet  # transfer learning + fine-tuning
```

### 2) Evaluate

```powershell
python evaluate.py
```

### 3) Application (recommended)

```powershell
streamlit run app.py
```

The app opens in your browser with four tabs:

| Tab | What it does |
|---|---|
| Live Camera | webcam emotion recognition with confidence bars |
| Photo / Upload | analyse an uploaded picture or a snapshot |
| Performance | accuracy, precision, recall, F1, confusion matrix |
| About | simple explanation of the project |

### 4) Plain OpenCV window (optional)

```powershell
python realtime_app.py
```

Keys: **q** quit, **s** save screenshot, **b** toggle probability bars.

---

## If the camera keeps saying "neutral"

This was caused by two real bugs, now fixed:

1. **Preprocessing mismatch.** The webcam image was prepared differently from the
   training images. Now `src/preprocessing.py` is the only place that prepares an
   image, and `models/deepfer_metadata.json` records exactly how the model was
   trained so live prediction copies it.
2. **Unbalanced training.** `disgust` has only 436 images, so the model ignored it.
   Training now uses **class weights** so rare emotions matter as much as common ones.

Extra controls if a face is still hard to read:

- Increase **Balance correction** in the sidebar (pushes back against common classes).
- Increase **Frame smoothing** for a steadier label.
- Sit facing your light source; a bright window behind you makes the face too dark.

---

## What this project covers (deliverables)

| Objective | Where it is done |
|---|---|
| Data collection & preprocessing | `src/data_loader.py`, `src/preprocessing.py` |
| Augmentation (rotation, scaling, flipping) | `src/data_loader.py` |
| CNN architecture | `build_custom_cnn` in `src/model_builder.py` |
| Transfer Learning + fine-tuning | `build_mobilenet_transfer`, phase 2 in `train.py` |
| Training & hyperparameters | `train.py`, `config.py` |
| Accuracy, precision, recall, F1 | `evaluate.py`, `src/utils.py` |
| Real-time processing | `src/predictor.py`, `realtime_app.py` |
| Application development | `app.py` (Streamlit interface) |
| Performance optimization | small 48x48 input, smoothing, single model load |
| Documentation & reporting | `README.md`, `docs/` |
| Deployment & testing | run locally on webcam and real photos |

For a longer walkthrough in simple English:

- [docs/HOW_THE_PROJECT_WORKS.md](docs/HOW_THE_PROJECT_WORKS.md)
- [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md)
