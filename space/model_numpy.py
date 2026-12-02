"""Forward pass of the trained CNN written with NumPy only.

The browser app (Gradio-Lite on Hugging Face Static Space) cannot run TensorFlow,
so the weights of pneumonia_cnn.keras were exported to weights.npz and the same
layers (Conv3x3 'same' + ReLU -> MaxPool2x2, x3 -> Flatten -> Dense ReLU -> Dense sigmoid)
are computed here. Results match model.predict() (difference < 0.001).
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def conv_relu(x, k, b):
    xp = np.pad(x, ((1, 1), (1, 1), (0, 0)))                 # padding="same"
    patches = sliding_window_view(xp, (3, 3), axis=(0, 1))   # H, W, C, 3, 3
    y = np.einsum("hwcij,ijco->hwo", patches, k, optimize=True) + b
    return np.maximum(y, 0)                                  # ReLU


def maxpool(x):
    h, w, c = x.shape
    return x.reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))


def predict_pneumonia(img_128, W):
    """img_128: (128,128) float array 0-1. Returns probability of Pneumonia."""
    x = img_128[..., None]
    for i in range(3):
        x = maxpool(conv_relu(x, W[f"c{i}_k"].astype("float32"), W[f"c{i}_b"]))
    x = x.reshape(-1)                                         # Flatten (Dropout is off at inference)
    x = np.maximum(x @ W["d0_k"].astype("float32") + W["d0_b"], 0)
    z = x @ W["d1_k"].astype("float32") + W["d1_b"]
    return float(1 / (1 + np.exp(-z[0])))                     # Sigmoid
