# Pneumonia Classification from Chest X-rays (Customized CNN)

**Student:** Emir Anış · **Course:** Deep Learning, Lab L4 – Vizja University · **Lab Assignment 1 – DL3**

🔗 **Live app:** https://huggingface.co/spaces/Emiraniis/pneumonia-xray-cnn

A CNN built and trained from scratch (no pre-trained model) that classifies a chest X-ray as **Normal** or **Pneumonia**, plus a web app where you can upload an image and get the prediction with class probabilities.

> ⚠️ Academic project only. This is **not** a medical diagnostic tool.

## Results (independent test set, 60 images, Pneumonia = positive class)

| Metric | Value |
|---|---|
| Accuracy | 96.67% |
| Precision | 96.67% |
| Recall / Sensitivity | 96.67% |
| Specificity | 96.67% |
| F1-score | 96.67% |
| Confusion matrix | TP 29 · TN 29 · FP 1 · FN 1 |
| Training time | ≈ 74 s (25 epochs, CPU) |
| Model size | 49.1 MB (`.keras`), 4.29 M parameters |
| Inference time | ≈ 76 ms / image (CPU, batch 1, average of 50 runs) |

![Training curves](images/training_curves.png)
![Confusion matrix](images/confusion_matrix.png)

## Dataset
- Kaggle *Chest X-Ray Images (Pneumonia)* (Kermany et al., 2018), copy from [probml/chest_xray_kaggle](https://github.com/probml/chest_xray_kaggle).
- Limited, balanced subset: **400 images** (200 Normal + 200 Pneumonia) from the training folder, **one image per patient** so no patient appears in two splits.
- Grayscale, resized to 128×128, stored in `data/chest_xray_400_128.npz`.
- Split **70 / 15 / 15** (280 / 60 / 60), stratified. Augmentation (rotation, zoom, shift, contrast) only on the training set.

## Model
Input 128×128×1 → Conv(32)+MaxPool → Conv(64)+MaxPool → Conv(128)+MaxPool → Flatten → Dropout 0.5 → Dense(128, ReLU) → Dense(1, Sigmoid).
Adam (lr 0.001), binary cross-entropy, batch 16, EarlyStopping (patience 5, best weights restored).
A version with BatchNormalization was also tried, but it stayed at 50% validation accuracy on this small dataset, so it was removed.

## Files
| File | Content |
|---|---|
| `Pneumonia_CNN_Emir_Anis.ipynb` | Full notebook: data, preprocessing, CNN, training, evaluation (runs in Google Colab) |
| `pneumonia_cnn.keras` | Saved trained model |
| `app.py` | Gradio web app (local / Colab version, loads `pneumonia_cnn.keras` with TensorFlow) |
| `space/index.html` | Deployed web app (Hugging Face Static Space) |
| `space/cnn.js`, `space/weights.bin`, `space/weights.json` | Same CNN forward pass in JavaScript + the trained weights exported from `pneumonia_cnn.keras` |
| `requirements.txt` | Dependencies for `app.py` |
| `data/` | Prepared 400-image dataset |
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
- Very small dataset; the 60-image test set means one error = 1.7%.
- On the 6 sample images from the *original* Kaggle test folder (a different collection), 2 of 3 Normal images were predicted as Pneumonia. The model is biased toward Pneumonia on images that look different from its training data, so it does not generalize well yet. More data and more varied images would be the next step.
- 128×128 grayscale loses detail.

## Credits
Dataset: Kermany, D., Zhang, K., Goldbaum, M. (2018), *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*, Mendeley Data; Kaggle version by Paul Mooney. Libraries: TensorFlow/Keras, scikit-learn, Gradio. Assignment brief: "Customized CNN Human Disease Classification" (Vizja DL Lab).
