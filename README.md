# DeepFER: Facial Emotion Recognition Using Deep Learning

**Domain:** Deep Learning for Computer Vision

DeepFER reads a face from an image or live webcam and predicts one of **seven emotions**:
angry, disgust, fear, happy, neutral, sad, surprise.

This project uses **Convolutional Neural Networks (CNNs)** and **Transfer Learning**.
It does **not** use a local `.venv`. Use your existing environment **`D:\myenv`** (Python with TensorFlow already installed).

---

## Dataset path

Your images are already here:

```text
images/archive-3/
  train/
    angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
  test/
    angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
```

Full path:

`D:\DeepFER Facial Emotion Recognition Using Deep Learning\images\archive-3`

---

## Project structure

```text
DeepFER Facial Emotion Recognition Using Deep Learning/
├── config.py              # paths and training settings
├── train.py               # train the model
├── evaluate.py            # test accuracy / precision / recall / F1
├── realtime_app.py        # live webcam emotion app
├── requirements.txt       # package list (for reference only)
├── images/archive-3/      # your dataset
├── models/                # saved .keras models (created after training)
├── outputs/               # plots, metrics, screenshots
├── src/
│   ├── data_loader.py     # load images + augmentation
│   ├── model_builder.py   # CNN + MobileNet transfer learning
│   └── utils.py           # metrics and charts
└── docs/
    ├── HOW_THE_PROJECT_WORKS.md
    └── PROJECT_REPORT.md
```

---

## How to run (with myenv)

Open PowerShell:

```powershell
D:\myenv\Scripts\Activate.ps1
cd "D:\DeepFER Facial Emotion Recognition Using Deep Learning"
```

### 1) Train

```powershell
python train.py
```

Optional:

```powershell
python train.py --model cnn
python train.py --epochs 15
python train.py --fine-tune
```

### 2) Evaluate

```powershell
python evaluate.py
```

### 3) Real-time app

```powershell
python realtime_app.py
```

Press **q** to quit, **s** to save a screenshot into `outputs/`.

---

## What this project covers (deliverables)

| Objective | How it is done here |
|---|---|
| Data collection & preprocessing | Loads labeled folders from `images/archive-3` |
| Augmentation (rotation, scaling, flipping) | `ImageDataGenerator` in `src/data_loader.py` |
| CNN model | Custom CNN option in `src/model_builder.py` |
| Transfer Learning | MobileNetV2 + emotion head (default) |
| Training & evaluation | `train.py` + `evaluate.py` |
| Metrics | Accuracy, Precision, Recall, F1-score |
| Real-time processing | Webcam face detect + classify in `realtime_app.py` |
| Application | OpenCV live window with emotion labels |
| Documentation | `README.md` + `docs/` |

---

## Simple explanation

1. Faces in the dataset are already sorted into emotion folders.
2. During training we randomly rotate, zoom, and flip images so the model does not memorize only one look.
3. The model learns patterns (eyes, mouth, eyebrows) that match each emotion.
4. We check the model on the **test** set with standard metrics.
5. The webcam app finds a face, crops it, and asks the model: “Which emotion is this?”

For a longer walkthrough in simple English, open:

- [docs/HOW_THE_PROJECT_WORKS.md](docs/HOW_THE_PROJECT_WORKS.md)
- [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md)
