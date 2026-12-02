# Pneumonia Classification from Chest X-rays (Customized CNN)

**Student:** Emir Anış · **Course:** Deep Learning, Lab L4 – Vizja University · **Lab Assignment 1 – DL3**

🔗 **Live app:** https://huggingface.co/spaces/Emiraniis/pneumonia-xray-cnn

A CNN built and trained from scratch (no pre-trained model) that classifies a chest X-ray as **Normal** or **Pneumonia**, plus a web app where you can upload an image and get the prediction with class probabilities.

> ⚠️ Academic project only. This is **not** a medical diagnostic tool.

## Results (final model)

| Metric | Own test set (60 images) | Original Kaggle test set (624 new images) |
|---|---|---|
| Accuracy | 95.0% | 88.9% |
| Precision | 100% | 93.5% |
| Recall / Sensitivity | 90.0% | 88.5% |
| Specificity | 100% | 89.7% |
| F1-score | 94.7% | 90.9% |
| Confusion matrix | TP 27 · TN 30 · FP 0 · FN 3 | TP 345 · TN 210 · FP 24 · FN 45 |

Pneumonia = positive class. Training time ≈ 71 s (CPU), model size 49.1 MB (`.keras`, 4.29 M parameters), inference ≈ 75 ms / image (CPU, batch 1) and ≈ 0.2 s in the browser app.

![Training curves](images/training_curves.png)
![Confusion matrix](images/confusion_matrix.png)
![Confusion matrix on Kaggle test set](images/confusion_matrix_kaggle_test.png)

## Model comparison (`experiments.py`)

| Version | Own test acc. | Kaggle test acc. (624) | Kaggle specificity |
|---|---|---|---|
| A: suggested CNN + light augmentation | 95.0% | 81.3% | 54.3% |
| B: A + BatchNormalization | 50.0% | 62.5% | 0% |
| C: A without augmentation | 95.0% | 75.6% | 37.6% |
| **D: A + strong augmentation (final)** | 90.0% | **87.5%** | **72.2%** |
| E: GlobalAveragePooling | 83.3% | 72.3% | 65.4% |
| F: E + strong augmentation | 86.7% | 72.8% | 56.8% |

All good versions look the same on the small own test set; the difference appears on new X-rays. Strong augmentation (brightness, contrast, zoom) made the model much more robust.

## Dataset
- Kaggle *Chest X-Ray Images (Pneumonia)* (Kermany et al., 2018), copy from [probml/chest_xray_kaggle](https://github.com/probml/chest_xray_kaggle).
- Limited, balanced subset: **400 images** (200 Normal + 200 Pneumonia) from the training folder, **one image per patient** so no patient appears in two splits.
- Grayscale, resized to 128×128, stored in `data/chest_xray_400_128.npz`.
- Split **70 / 15 / 15** (280 / 60 / 60), stratified. Augmentation (rotation, zoom, shift, contrast, brightness) only on the training set.
- Extra evaluation on the full original Kaggle **test** folder (624 images, `data/kaggle_test_624_128.npz`), never used for training.

## Model
Input 128×128×1 → Conv(32)+MaxPool → Conv(64)+MaxPool → Conv(128)+MaxPool → Flatten → Dropout 0.5 → Dense(128, ReLU) → Dense(1, Sigmoid).
Adam (lr 0.001), binary cross-entropy, batch 16, EarlyStopping (patience 8, best weights restored).

## Files
| File | Content |
|---|---|
| `Pneumonia_CNN_Emir_Anis.ipynb` | Full notebook: data, preprocessing, CNN, training, evaluation (runs in Google Colab) |
| `pneumonia_cnn.keras` | Saved trained model |
| `app.py` | Gradio web app (local / Colab version, loads `pneumonia_cnn.keras` with TensorFlow) |
| `space/index.html` | Deployed web app (Hugging Face Static Space) |
| `space/cnn.js`, `space/weights.bin`, `space/weights.json` | Same CNN forward pass in JavaScript + the trained weights exported from `pneumonia_cnn.keras` |
| `requirements.txt` | Dependencies for `app.py` |
| `data/` | Prepared 400-image dataset + 624-image Kaggle test set |
| `experiments.py` | Script that trains and compares the 6 model versions |
| `samples/` | 6 X-rays from the original Kaggle **test** folder (never used in training) to try the app |
| `images/` | Figures from the notebook |

## Run
```bash
pip install -r requirements.txt
python app.py
```
Notebook: open `Pneumonia_CNN_Emir_Anis.ipynb` in Google Colab and run all cells (the data file is downloaded from this repo).

**Deployment:** Hugging Face Spaces (Static Space, free). Gradio Spaces need a paid Hugging Face plan, and Gradio-Lite (Gradio in the browser) failed with package errors, so the deployed page is plain HTML/JavaScript with the same features (upload, preview, Classify, class probabilities, Reset, disclaimer). The trained weights were exported from `pneumonia_cnn.keras` to `weights.bin` and the same layers are computed in `cnn.js`; its outputs match `model.predict()` (difference < 0.001). `app.py` is the Gradio version of the app for running locally or in Colab.

## Limitations
- Very small dataset (400 images); results change a bit with the random seed.
- Version D was chosen after looking at the Kaggle test results, so 88.9% is slightly optimistic.
- 45 of 390 pneumonia cases in the Kaggle test set were missed (false negatives) – the most dangerous error in medicine. A lower threshold or more data would help.
- 128×128 grayscale loses detail.

## Credits
Dataset: Kermany, D., Zhang, K., Goldbaum, M. (2018), *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*, Mendeley Data; Kaggle version by Paul Mooney. Libraries: TensorFlow/Keras, scikit-learn, Gradio. Assignment brief: "Customized CNN Human Disease Classification" (Vizja DL Lab).
