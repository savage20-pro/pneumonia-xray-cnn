"""Gradio app (local / Colab version) - loads the saved Keras model.

Run:  pip install -r requirements.txt  &&  python app.py
The public Hugging Face version (space/index.html) runs the same model in the browser.
"""
import numpy as np
import gradio as gr
from tensorflow import keras

model = keras.models.load_model("pneumonia_cnn.keras")


def classify(image):
    if image is None:
        return "Please upload an image first.", None
    img = image.convert("L").resize((128, 128))
    x = np.array(img, dtype="float32").reshape(1, 128, 128, 1) / 255.0
    p = float(model.predict(x, verbose=0)[0][0])
    label = "Pneumonia" if p >= 0.5 else "Normal"
    return f"Prediction: {label}", {"Normal": 1 - p, "Pneumonia": p}


with gr.Blocks(title="Pneumonia X-ray Classifier") as demo:
    gr.Markdown("# 🫁 Pneumonia Classification from Chest X-rays\n"
                "Customized CNN trained from scratch (400 images, 95% on its own test set and 88.9% on 624 new Kaggle test X-rays). "
                "Upload a chest X-ray (JPG, JPEG, PNG) and press **Classify Image**.")
    gr.Markdown("⚠️ **For academic and research use only. Not a medical diagnostic tool.**")
    with gr.Row():
        inp = gr.Image(type="pil", label="Chest X-ray", sources=["upload"])
        with gr.Column():
            pred = gr.Textbox(label="Predicted class")
            probs = gr.Label(label="Class-wise probability", num_top_classes=2)
    with gr.Row():
        btn = gr.Button("Classify Image", variant="primary")
        gr.ClearButton([inp, pred, probs], value="Reset / Clear")
    btn.click(classify, inputs=inp, outputs=[pred, probs])

if __name__ == "__main__":
    demo.launch()
