"""Simple prediction helper to load a trained model and predict a single image."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

from src.utils import pad_to_square_pil, get_device

logger = logging.getLogger("predict")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def build_transform(img_size: int = 224):
    return transforms.Compose([
        transforms.Lambda(lambda img: pad_to_square_pil(img, fill=255)),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def load_model(weights_path: Path, num_classes: int):
    model = models.mobilenet_v3_small(pretrained=False)
    import torch.nn as nn

    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(nn.Linear(in_features, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, num_classes))
    model.load_state_dict(torch.load(weights_path, map_location=get_device()))
    model.to(get_device())
    model.eval()
    return model


def predict_image(image_path: Path, model, class_names, img_size: int = 224) -> Tuple[str, float]:
    img = Image.open(image_path).convert("RGB")
    transform = build_transform(img_size)
    x = transform(img).unsqueeze(0).to(get_device())
    with torch.no_grad():
        out = model(x)
        probs = torch.softmax(out, dim=1).cpu().numpy()[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx]) * 100.0
        return class_names[idx], conf


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--img-size", type=int, default=224)
    args = p.parse_args()

    # for a quick run we assume two classes in alphabetical order from dataset
    # User can replace this with their exact names
    class_names = ["good", "bad"]
    model = load_model(args.weights, num_classes=len(class_names))
    cls, conf = predict_image(args.image, model, class_names, img_size=args.img_size)
    print(f"Prediction: {cls}")
    print(f"Confidence: {conf:.1f}%")
