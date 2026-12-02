import numpy as np
import gradio as gr
from model_numpy import predict_pneumonia

W = dict(np.load("weights.npz"))


def classify(image):
    if image is None:
        return "Please upload an image first.", None
    img = image.convert("L").resize((128, 128))
    x = np.array(img, dtype="float32") / 255.0
    p = predict_pneumonia(x, W)
    label = "Pneumonia" if p >= 0.5 else "Normal"
    return f"Prediction: {label}", {"Normal": 1 - p, "Pneumonia": p}


with gr.Blocks(title="Pneumonia X-ray Classifier") as demo:
    gr.Markdown("# 🫁 Pneumonia Classification from Chest X-rays\n"
                "Customized CNN trained from scratch on 400 chest X-rays (Kaggle Chest X-Ray Pneumonia), "
                "test accuracy 96.7%. Upload a chest X-ray (JPG, JPEG, PNG) and press **Classify Image**. "
                "The model runs in your browser (first load can take ~30 s).")
    gr.Markdown("⚠️ **For academic and research use only. This is NOT a medical diagnostic tool.** "
                "Do not upload images with private patient information.")
    with gr.Row():
        inp = gr.Image(type="pil", label="Chest X-ray (preview)", sources=["upload"])
        with gr.Column():
            pred = gr.Textbox(label="Predicted class")
            probs = gr.Label(label="Class-wise probability", num_top_classes=2)
    with gr.Row():
        btn = gr.Button("Classify Image", variant="primary")
        gr.ClearButton([inp, pred, probs], value="Reset / Clear")
    btn.click(classify, inputs=inp, outputs=[pred, probs])
    gr.Markdown("Emir Anış · Deep Learning Lab L4, Vizja University · "
                "[Code on GitHub](https://github.com/savage20-pro/pneumonia-xray-cnn)")

demo.launch()

