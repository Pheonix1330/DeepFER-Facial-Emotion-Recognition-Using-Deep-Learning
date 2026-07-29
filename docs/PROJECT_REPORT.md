# DeepFER Project Report

**Project title:** DeepFER: Facial Emotion Recognition Using Deep Learning  
**Domain:** Deep Learning for Computer Vision  
**Environment:** Existing `D:\myenv` (no project `.venv`)

---

## 1. Project description

DeepFER is a deep learning system that recognizes human emotions from facial images.  
It is trained on labeled face photos and can also run on a live webcam.

The system focuses on seven emotions:

angry, disgust, fear, happy, neutral, sad, surprise.

The goal is a robust and efficient FER system with strong accuracy and real-time capability, using CNNs and Transfer Learning, plus data augmentation and fine-tuning.

---

## 2. Project background

Customer satisfaction and user mood are often measured with surveys. Surveys are slow and limited. A vision-based approach can estimate emotional state from faces more quickly.

FER is useful in mental health monitoring, HCI, customer service, and security.  
It is hard because emotion differences can be subtle, and lighting, pose, age, and culture vary a lot.

Traditional handcrafted features and rule-based methods struggle to generalize. Deep learning learns features from data and usually handles real-world variation better.

---

## 3. Dataset overview

### Source location

```text
D:\DeepFER Facial Emotion Recognition Using Deep Learning\images\archive-3
```

### Structure

- `train/` — training images  
- `test/` — held-out test images  
- Each split contains seven class folders listed above.

### Image characteristics

- Face-centered grayscale-style FER images (loaded as RGB for the network)
- Diverse faces and expressions suitable for classification
- Labels come from folder names (one emotion per image)

### Approximate counts (on this machine)

| Split | angry | disgust | fear | happy | neutral | sad | surprise |
|------|------:|--------:|-----:|------:|--------:|----:|---------:|
| train | 3995 | 436 | 4097 | 7215 | 4965 | 4830 | 3171 |
| test | 958 | 111 | 1024 | 1774 | 1233 | 1247 | 831 |

Note: `disgust` is smaller than other classes. The model may find that class harder; class weighting or more augmentation can help later if needed.

---

## 4. Specific objectives and how they were met

### Data collection and preprocessing

- Used the provided train/test emotion folders.
- Resized images to a fixed size and scaled pixel values.
- Applied augmentation during training: rotation, scaling/zoom, flipping.

### Model development

- Implemented a custom CNN.
- Implemented Transfer Learning with MobileNetV2 (default).
- Optional fine-tuning of later MobileNet layers.

### Training and evaluation

- Trained with validation monitoring, early stopping, and learning-rate scheduling.
- Evaluated with accuracy, precision, recall, and F1-score.
- Saved confusion matrix and training curves under `outputs/`.

### Real-time processing

- Webcam pipeline detects faces and classifies emotion every frame.

### Application development

- Simple OpenCV application for live demos in HCI / monitoring style use cases.

### Performance optimization

- Lightweight backbone, moderate input size, and efficient OpenCV face detection.

### Documentation and reporting

- README + simple how-it-works guide + this report.

### Deployment and testing

- Local deployment via `realtime_app.py` for real-world webcam testing.

---

## 5. Method summary

1. Load images from `images/archive-3/train` and `test`.  
2. Augment training images.  
3. Train MobileNetV2 transfer model (or custom CNN).  
4. Save best weights to `models/deepfer_best.keras`.  
5. Evaluate on test set and write metrics to `outputs/`.  
6. Run real-time app for live recognition.

---

## 6. How to reproduce results

```powershell
D:\myenv\Scripts\Activate.ps1
cd "D:\DeepFER Facial Emotion Recognition Using Deep Learning"
python train.py
python evaluate.py
python realtime_app.py
```

Configuration (epochs, image size, model type) lives in `config.py`.

---

## 7. Challenges and practical notes

- **Class imbalance:** disgust has fewer samples.  
- **Subtle emotions:** fear/sad/neutral can look similar.  
- **Real-time lighting:** webcam quality affects confidence; the app uses a confidence threshold.  
- **No `.venv`:** dependencies are expected inside `myenv`.

---

## 8. Conclusion

DeepFER connects a labeled face dataset to a modern deep learning pipeline and a live demo app.  
It covers the full lifecycle asked in the deliverables: data prep, model design, training, evaluation, real-time use, documentation, and local testing.
