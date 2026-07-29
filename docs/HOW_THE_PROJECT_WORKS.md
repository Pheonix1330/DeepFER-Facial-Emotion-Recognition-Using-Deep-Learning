# How DeepFER Works (Simple English)

This note explains the project in plain language: **what it does**, **how it works**, and **how you built it**.

---

## What is DeepFER?

DeepFER is a computer vision project. It looks at a human face and tries to say which emotion the person shows.

The seven emotions are:

1. Angry  
2. Sad  
3. Happy  
4. Fear  
5. Neutral  
6. Disgust  
7. Surprise  

These names match the folders inside your dataset.

---

## Why this project?

Surveys and forms are slow if you want to know how someone feels. Facial Emotion Recognition (FER) can help in places like:

- mental health monitoring  
- human-computer interaction (HCI)  
- customer service  
- security / attention systems  

Old methods used hand-made rules and features. They often failed on new faces, lighting, or cameras. Deep learning learns useful features from many labeled images, so it usually generalizes better.

---

## Where are the images?

Your images live at:

```text
D:\DeepFER Facial Emotion Recognition Using Deep Learning\images\archive-3
```

Inside that folder:

- `train/` — images used to teach the model  
- `test/` — images used only to check the model  

Each of those has seven subfolders (one per emotion).  
Example: a happy training face is under `train/happy/`.

This is a standard image-classification layout. The **folder name is the label**.

---

## How did you do the project? (Step by step)

### 1) Data collection and preprocessing

- Used a public-style FER dataset already split into train and test.
- Kept seven clear emotion classes.
- Resized faces to a fixed size (`96 x 96` in `config.py`) so the model always sees the same input shape.
- Converted pixels to the range 0–1 (divide by 255).

### 2) Data augmentation

To make the model stronger on new faces, training images are randomly changed:

- **Rotation** — small turns left/right  
- **Scaling / zoom** — slightly closer or farther  
- **Flipping** — mirror left/right  

This matches the project goal: more variety without collecting brand-new photos.

### 3) Model development

Two model options are available in `src/model_builder.py`:

**A) Custom CNN**  
A network made of convolution layers that learn edges → face parts → emotion patterns.

**B) Transfer Learning (default: MobileNetV2)**  
Start from a model that already learned general vision skills on ImageNet.  
Then add a small “emotion head” and train it on your FER data.  
This is usually faster and stronger than training everything from zero.

You can also **fine-tune** the last part of MobileNet (`python train.py --fine-tune`) so it adapts more closely to faces.

### 4) Training and evaluation

- Run `python train.py` to train.
- The script watches validation accuracy and saves the best model into `models/`.
- Run `python evaluate.py` on the **test** set.
- Metrics saved and printed:
  - Accuracy  
  - Precision  
  - Recall  
  - F1-score  
- A confusion matrix image is saved in `outputs/` so you can see which emotions get mixed up (for example fear vs surprise).

### 5) Real-time processing

`realtime_app.py` does this loop:

1. Read a webcam frame.  
2. Detect faces with OpenCV Haar Cascade.  
3. Crop each face.  
4. Run the trained DeepFER model.  
5. Draw the emotion name and confidence on the screen.

This gives live emotion recognition from a video feed.

### 6) Application development

The app is a simple desktop window (OpenCV). It is easy to demo for HCI or mental-health style prototypes.  
Keys:

- `q` quit  
- `s` save a screenshot to `outputs/`

### 7) Performance optimization

- MobileNetV2 is a lightweight backbone (good for speed).  
- Image size 96×96 keeps inference fast.  
- Learning-rate reduction and early stopping avoid wasted epochs.  
- Face crop + single forward pass keeps latency low for real-time use.

### 8) Documentation and reporting

- `README.md` — quick start  
- This file — simple “how it works”  
- `PROJECT_REPORT.md` — fuller report style write-up  

### 9) Deployment / testing

After training, you “deploy” locally by running the webcam app and testing on real faces under different lighting. Feedback from that testing can guide more training or fine-tuning.

---

## Environment note (no `.venv`)

This project intentionally does **not** create a `.venv`.  
You already have **`D:\myenv`** with the needed packages (TensorFlow, OpenCV, scikit-learn, etc.).

Activate it, then run the Python scripts from the project folder.

---

## End-to-end picture

```text
Labeled face images
        |
        v
Preprocess + Augment (rotate / zoom / flip)
        |
        v
Train CNN or MobileNet (Transfer Learning)
        |
        v
Evaluate (Accuracy, Precision, Recall, F1)
        |
        v
Real-time webcam app (detect face -> predict emotion)
```

That is the full DeepFER pipeline in simple terms.
