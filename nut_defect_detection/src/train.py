"""Training script for nut defect classification (POC).

Simple transfer learning using MobileNetV3 Small from torchvision.
Saves best model and training curves.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms

from src.utils import get_device, pad_to_square_pil, save_json

logger = logging.getLogger("train")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def build_transforms(img_size: int = 224):
    # Pad to square then resize -> normalize
    common = [
        transforms.Lambda(lambda img: pad_to_square_pil(img, fill=255)),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
    data_transforms = {
        "train": transforms.Compose([
            transforms.RandomRotation(10),
            transforms.RandomResizedCrop(img_size, scale=(0.9, 1.0)),
            transforms.ColorJitter(brightness=0.05, contrast=0.05),
            *common,
        ]),
        "val": transforms.Compose([*common]),
        "test": transforms.Compose([*common]),
    }
    return data_transforms


def create_dataloaders(data_dir: Path, batch_size: int, img_size: int):
    data_transforms = build_transforms(img_size)
    datasets_map = {x: datasets.ImageFolder(data_dir / x, transform=data_transforms[x]) for x in ["train", "val", "test"]}
    dataloaders = {x: torch.utils.data.DataLoader(datasets_map[x], batch_size=batch_size, shuffle=(x=="train"), num_workers=2) for x in datasets_map}
    dataset_sizes = {x: len(datasets_map[x]) for x in datasets_map}
    class_names = datasets_map["train"].classes
    return dataloaders, dataset_sizes, class_names


def initialize_model(num_classes: int):
    model = models.mobilenet_v3_small(pretrained=True)
    # Replace classifier
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(nn.Linear(in_features, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, num_classes))
    return model


def train(data_dir: Path, output_dir: Path, epochs: int = 8, batch_size: int = 16, img_size: int = 224):
    device = get_device()
    logger.info("Using device: %s", device)

    dataloaders, dataset_sizes, class_names = create_dataloaders(data_dir, batch_size, img_size)
    num_classes = len(class_names)

    model = initialize_model(num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    best_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        logger.info("Epoch %d/%d", epoch + 1, epochs)
        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = float(running_corrects.double() / dataset_sizes[phase])
            logger.info("%s Loss: %.4f Acc: %.4f", phase, epoch_loss, epoch_acc)

            if phase == "train":
                history["train_loss"].append(epoch_loss)
                history["train_acc"].append(epoch_acc)
            else:
                history["val_loss"].append(epoch_loss)
                history["val_acc"].append(epoch_acc)

                # deep copy the model
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    output_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), str(output_dir / "best_model.pth"))
                    logger.info("Saved best model (acc %.4f)", best_acc)

    # Save history and produce plots
    save_json(history, output_dir / "history.json")

    plt.figure()
    plt.plot(history["train_acc"], label="train_acc")
    plt.plot(history["val_acc"], label="val_acc")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.savefig(output_dir / "accuracy.png")
    logger.info("Training complete. Best val acc: %.4f", best_acc)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Train MobileNetV3 on nut defect dataset")
    p.add_argument("--data-dir", type=Path, default=Path("../dataset"), help="Path to dataset root with train/val/test subfolders")
    p.add_argument("--output-dir", type=Path, default=Path("../outputs"), help="Where to save models and plots")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--img-size", type=int, default=224)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        train(args.data_dir, args.output_dir, epochs=args.epochs, batch_size=args.batch_size, img_size=args.img_size)
    except Exception:
        logger.exception("Training failed")
