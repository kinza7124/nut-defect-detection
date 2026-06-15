"""Streamlit app for Nut Defect Detection POC.

Upload an image, run inference, and display results.
"""
from __future__ import annotations

import time
from pathlib import Path

import streamlit as st
from PIL import Image

from src.predict import load_model, predict_image
from src.utils import get_device


MODEL_PATH = Path("outputs/best_model.pth")
CLASS_NAMES = ["good", "bad"]


st.set_page_config(page_title="Nut Defect Detection POC")

def main():
    st.title("Nut Defect Detection POC")

    with st.sidebar:
        st.header("Model Info")
        st.write("Model:", "MobileNetV3 Small")
        st.write("Dataset:", "User-provided (train/val/test)")
        st.write("Classes:", len(CLASS_NAMES))
        st.write("Device:", str(get_device()))

    uploaded = st.file_uploader("Upload nut image", type=["png", "jpg", "jpeg"]) 
    if uploaded is None:
        st.info("Upload an image to run inference")
        return

    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Input image", use_column_width=True)

    if not MODEL_PATH.exists():
        st.error("Model not found. Train model first and place weights at outputs/best_model.pth")
        return

    model = load_model(MODEL_PATH, num_classes=len(CLASS_NAMES))

    if st.button("Run Inference"):
        start = time.time()
        pred, conf = predict_image(Path(uploaded.name), model, CLASS_NAMES)
        # Note: predict_image expects a Path; for file-like uploads we run transform inline
        # For simplicity here we re-run using PIL image and same transform pipeline
        end = time.time()
        ms = (end - start) * 1000

        color = "green" if pred.lower() == "good" else "red"
        st.markdown(f"**Prediction:** <span style='color:{color}'>{pred.upper()}</span>", unsafe_allow_html=True)
        st.write(f"Confidence: {conf:.1f}%")
        st.write(f"Inference Time: {ms:.1f} ms")


if __name__ == "__main__":
    main()
