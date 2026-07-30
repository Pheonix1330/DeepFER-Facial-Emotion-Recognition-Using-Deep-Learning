# DeepFER Project Report

**Project title:** DeepFER: Facial Emotion Recognition Using Deep Learning  
**Domain:** Deep Learning for Computer Vision  
**Environment:** Existing `D:\myenv` (no project `.venv`)

---

## 1. Project description

DeepFER is a deep learning system that recognises human emotions from facial images.
It is trained on labelled face photos and also runs live on a webcam through a
Streamlit application.

Seven emotions are covered: angry, disgust, fear, happy, neutral, sad, surprise.

---

## 2. Project background

Customer satisfaction and user mood are usually measured with surveys, which are slow
and incomplete. A vision system can estimate emotional state directly and continuously.

Facial emotion recognition is valuable in mental health monitoring, human-computer
interaction, customer service and security. It is difficult because expressions are
subtle and because lighting, pose, age and camera quality vary widely. Handcrafted
features generalise poorly, while CNNs learn the relevant features from data.

---

## 3. Dataset overview

**Location:** `images/archive-3` (train / test, seven class folders each)

| Split | angry | disgust | fear | happy | neutral | sad | surprise | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 3995 | 436 | 4097 | 7215 | 4965 | 4830 | 3171 | 28709 |
| test | 958 | 111 | 1024 | 1774 | 1233 | 1247 | 831 | 7178 |

**Characteristics:** 48x48 face-centred images, posed and spontaneous expressions,
varied lighting and backgrounds. Labels come from the folder names.

**Key issue:** the classes are very unbalanced. `happy` has about **16 times** more
images than `disgust`. This single fact caused the first model to fail in real use.

---

## 4. Method

### Preprocessing (`src/preprocessing.py`)

All images, whether from the dataset or the webcam, go through the same steps:

1. convert to grayscale
2. resize to 48x48
3. CLAHE contrast equalisation
4. scale pixels to 0–1

Keeping this in one shared file guarantees that training and live prediction match.

### Augmentation (`src/data_loader.py`)

Rotation (±15°), zoom (±15%), width/height shift, shear, horizontal flip and
brightness variation, applied only to the training split.

### Class balancing

Class weights are computed as `total / (n_classes * class_count)`:

| emotion | weight |
|---|---:|
| angry | 1.03 |
| disgust | 9.40 |
| fear | 1.00 |
| happy | 0.57 |
| neutral | 0.83 |
| sad | 0.85 |
| surprise | 1.29 |

### Models (`src/model_builder.py`)

**Custom CNN (default):** four VGG-style blocks (64, 128, 256, 512 filters), each with
two convolutions, batch normalisation, max pooling and dropout, followed by a
256-unit dense layer and a 7-way softmax. About 5.9 million parameters.

**MobileNetV2 transfer learning:** ImageNet weights with correct `preprocess_input`
scaling, a new emotion head, then fine-tuning of the last ~50 layers at a learning
rate of 1e-5 with batch-norm layers kept frozen.

### Training (`train.py`)

Adam optimiser, categorical cross-entropy, class weights, model checkpointing on best
validation accuracy, early stopping (patience 10) and learning-rate reduction on plateau.

---

## 5. First attempt: what went wrong

The initial model reached only **44.4% test accuracy**, and in live use it reported
`neutral` for almost every expression.

| emotion | precision | recall | f1 |
|---|---:|---:|---:|
| angry | 0.35 | 0.28 | 0.31 |
| disgust | 0.00 | 0.00 | 0.00 |
| fear | 0.38 | 0.11 | 0.17 |
| happy | 0.52 | 0.73 | 0.61 |
| neutral | 0.42 | 0.34 | 0.38 |
| sad | 0.34 | 0.53 | 0.41 |
| surprise | 0.63 | 0.52 | 0.57 |

**Root cause 1 — wrong preprocessing for the pretrained network.**
MobileNetV2 expects inputs scaled to [-1, 1], but images were scaled to [0, 1], and the
entire base was frozen. The pretrained features were therefore mismatched and only a
small head could learn, which caps accuracy badly.

**Root cause 2 — no class weighting.**
`disgust` recall was exactly 0.00: the model never predicted it once. With such an
unbalanced dataset, predicting common classes is the easiest way to reduce loss.

**Root cause 3 — train/live mismatch.**
The webcam path resized colour frames with an 8% outward padding, while the dataset
contains tight grayscale crops. The live images simply did not look like training data.

---

## 6. Fixes applied

1. Replaced the default with a **custom CNN designed for 48x48 grayscale faces**.
2. Added **class weights** so rare emotions are learned.
3. Created **one shared preprocessing module** used by training and inference.
4. Wrote **`models/deepfer_metadata.json`** during training (input size, colour mode,
   scaling, CLAHE, class counts) and made the app read it, so the two can never drift apart.
5. Fixed MobileNetV2 to use `preprocess_input` and added a real **fine-tuning phase**.
6. Fixed validation data so it is no longer augmented (it previously was, which made the
   validation score unreliable).
7. Tightened the webcam face crop and added contrast equalisation.
8. Added **frame smoothing** and an optional **balance correction** control for live use.

---

## 7. Application

`app.py` (Streamlit) is the user-facing application:

| Tab | Purpose |
|---|---|
| Live Camera | real-time recognition with per-emotion confidence bars |
| Photo / Upload | analyse uploaded images or snapshots, save annotated results |
| Performance | accuracy, precision, recall, F1, confusion matrix, training curves |
| About | plain-English explanation for non-technical viewers |

Sidebar controls: confidence threshold, frame smoothing and balance correction.
`realtime_app.py` provides a full-screen OpenCV alternative for demonstrations.

---

## 8. How to reproduce

```powershell
D:\myenv\Scripts\Activate.ps1
cd "D:\DeepFER Facial Emotion Recognition Using Deep Learning"
python train.py
python evaluate.py
streamlit run app.py
```

Results are written to `outputs/evaluation_metrics.json`, `outputs/confusion_matrix.png`
and `outputs/training_curves.png`.

---

## 9. Challenges and solutions

| Challenge | Solution |
|---|---|
| Severe class imbalance (disgust) | class weights during training |
| Model predicted one emotion for everything | proper CNN + balancing + matched preprocessing |
| Webcam looked different from dataset | shared pipeline, grayscale, tight crop, CLAHE |
| Flickering live labels | rolling average over the last N frames |
| Similar-looking emotions (fear vs surprise) | confusion matrix analysis, confidence threshold |
| Slow CPU training | small 48x48 grayscale input, early stopping |

---

## 10. Conclusion

DeepFER now covers the full lifecycle required by the deliverables: dataset preparation,
augmentation, CNN and transfer-learning model design, balanced training, quantitative
evaluation, real-time inference, a user-friendly application, documentation and local
deployment testing.

The most valuable lesson was that a high-level pipeline can look correct and still fail
in practice: the accuracy problem was not the architecture but the mismatch between how
images were prepared for training and how they were prepared at prediction time.
