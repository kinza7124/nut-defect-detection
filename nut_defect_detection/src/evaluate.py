"""Evaluate a trained model on the test set and save metrics.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from torchvision import datasets, transforms, models

from src.utils import pad_to_square_pil, get_device, save_json

logger = logging.getLogger("evaluate")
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
    in_features = model.classifier[0].in_features
    import torch.nn as nn

    model.classifier = nn.Sequential(nn.Linear(in_features, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, num_classes))
    model.load_state_dict(torch.load(weights_path, map_location=get_device()))
    model.eval()
    return model


def evaluate(data_dir: Path, weights: Path, output: Path, img_size: int = 224) -> Dict:
    device = get_device()
    transform = build_transform(img_size)
    test_dataset = datasets.ImageFolder(data_dir / "test", transform=transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=2)

    class_names = test_dataset.classes
    model = load_model(weights, len(class_names)).to(device)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds).tolist()

    metrics = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "confusion_matrix": cm, "classes": class_names}
    output.mkdir(parents=True, exist_ok=True)
    save_json(metrics, output / "metrics.json")
    logger.info("Evaluation metrics saved to %s", output / "metrics.json")
    return metrics


def parse_args():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("../dataset"))
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("../outputs"))
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        evaluate(args.data_dir, args.weights, args.output)
    except Exception:
        logger.exception("Evaluation failed")
