# How DeepFER Works (Simple English)

This note explains the project in plain language: **what it does**, **how it works**, and **how you built it**.

---

## What is DeepFER?

DeepFER is a computer vision project. It looks at a human face and says which emotion the person shows.

The seven emotions are: **angry, sad, happy, fear, neutral, disgust, surprise**.

These names match the folders inside your dataset.

---

## Why this project?

Asking people how they feel with surveys is slow. A camera can estimate mood instantly. That is useful for:

- mental health monitoring
- human-computer interaction
- customer service feedback
- security and attention systems

Old methods used hand-written rules. They broke easily with new faces, angles, or lighting. Deep learning learns the patterns from thousands of labelled photos instead, so it handles real life much better.

---

## Where are the images?

```text
D:\DeepFER Facial Emotion Recognition Using Deep Learning\images\archive-3
```

- `train/` — images used to teach the model
- `test/` — images used only to check the model

Each has seven subfolders, one per emotion. **The folder name is the label.**

---

## How did you do the project? (Step by step)

### 1) Data collection and preprocessing

- Used a face dataset already split into train and test, with seven emotions.
- Every image is resized to **48 x 48** and converted to **grayscale**, because emotion comes from shapes (eyes, brows, mouth), not colour.
- Contrast is evened out (CLAHE) so a dark photo and a bright photo look similar to the model.
- Pixel values are scaled from 0–255 down to 0–1, which helps the network learn smoothly.

### 2) Data augmentation

Training images are randomly changed each time they are shown:

- **Rotation** — small turns left and right
- **Scaling / zoom** — slightly closer or farther
- **Flipping** — mirror left and right
- Small shifts and brightness changes

This creates variety without collecting new photos, so the model generalises better.

### 3) Handling unfair class sizes

The dataset is uneven. `happy` has 7215 training images but `disgust` has only 436.

Without a fix, the model learns a lazy shortcut: *"always guess a common emotion"*. That is exactly why the first version kept saying **neutral**.

The fix is **class weights**: a mistake on `disgust` counts about 9 times more than a mistake on `happy`, so the model must take rare emotions seriously.

### 4) Model development

Two options are in `src/model_builder.py`:

**A) Custom CNN (default)**  
Four blocks of convolution layers (64 → 128 → 256 → 512 filters). Early layers find edges, later layers find face parts, and the final layer picks one of the seven emotions. Batch normalisation and dropout keep training stable and prevent memorising.

**B) Transfer Learning (MobileNetV2)**  
Starts from a model already trained on millions of general images, then:
1. trains a new emotion head while the base is frozen,
2. **fine-tunes** the last layers at a very small learning rate so the features suit faces.

### 5) Training and evaluation

- `python train.py` trains and saves the best version to `models/`.
- Training stops early if validation accuracy stops improving, and the learning rate drops automatically when progress stalls.
- `python evaluate.py` measures **accuracy, precision, recall and F1-score** on the test images and draws a confusion matrix, which shows which emotions get mixed up (fear and surprise often do).

### 6) Real-time processing

`src/predictor.py` runs this loop:

1. Grab a webcam frame.
2. Find faces with OpenCV.
3. Cut out the face, slightly tighter than the detected box.
4. Prepare it **exactly** like a training image.
5. Predict the emotion.
6. Average the last few frames so the label does not flicker.

### 7) Application development

`app.py` is the user-friendly application, built with Streamlit:

- **Live Camera** — see yourself with the emotion and confidence bars
- **Photo / Upload** — test any picture or take a snapshot
- **Performance** — accuracy, precision, recall, F1, confusion matrix
- **About** — this explanation inside the app

There is also `realtime_app.py`, a plain OpenCV window for a full-screen demo.

### 8) Performance optimization

- Small 48 x 48 grayscale input keeps prediction fast enough for live video.
- The model is loaded once and reused, not reloaded per frame.
- Only detected face regions are sent to the model, not the whole picture.
- Frame averaging gives a stable answer without extra computing cost.

### 9) Documentation and reporting

- `README.md` — quick start
- this file — how it works, in simple English
- `PROJECT_REPORT.md` — full report with findings and challenges

### 10) Deployment and testing

You run it locally on your own webcam and real photos, then adjust the sliders (threshold, smoothing, balance correction) based on what you see. That feedback loop is the testing step.

---

## The bug that made the camera say "neutral"

Two things were wrong in the first version, and both are fixed:

**Problem 1 — the model was weak (44% accuracy).**  
It used MobileNetV2 with ImageNet weights, but the pictures were scaled to 0–1 while MobileNetV2 expects -1 to +1, and the whole base was frozen. The network never really learned faces, so it fell back on guessing common emotions.

**Problem 2 — no class balancing.**  
`disgust` scored 0% recall, meaning it was never predicted even once.

**The fixes:**

1. A proper CNN designed for 48 x 48 grayscale faces.
2. Class weights so rare emotions count more.
3. One shared preprocessing file, so the webcam image is treated exactly like a training image.
4. `models/deepfer_metadata.json` records the exact input format, so the app can never drift out of sync with the model again.
5. Frame smoothing plus a "balance correction" slider for live use.

---

## Environment note (no `.venv`)

This project does **not** create a `.venv`. Your `D:\myenv` already has TensorFlow, OpenCV, scikit-learn and Streamlit.

---

## End-to-end picture

```text
Labelled face images
        |
        v
Grayscale 48x48 + contrast fix + augmentation
        |
        v
CNN training with class weights
        |
        v
Evaluate (Accuracy, Precision, Recall, F1)
        |
        v
Application: webcam / photo -> face -> emotion
```
