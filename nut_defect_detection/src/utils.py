"""Utility helpers for nut_defect_detection project.

Simple, well-documented helpers: device selection, image padding/resizing,
dataset transforms, model save/load helpers.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
import torch

logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    """Return GPU device if available otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pad_to_square_pil(img: Image.Image, fill: int = 255) -> Image.Image:
    """Pad a PIL image to square with background `fill` while preserving aspect ratio.

    Args:
        img: input PIL Image
        fill: background gray/white value (0-255)

    Returns:
        padded PIL Image (square)
    """
    w, h = img.size
    if w == h:
        return img
    size = max(w, h)
    new_img = Image.new(img.mode, (size, size), color=(fill, fill, fill))
    paste_x = (size - w) // 2
    paste_y = (size - h) // 2
    new_img.paste(img, (paste_x, paste_y))
    return new_img


def save_json(obj, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        logger.info("Saved JSON: %s", path)
    except Exception:
        logger.exception("Failed to save JSON to %s", path)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def pil_to_numpy(img: Image.Image) -> np.ndarray:
    return np.array(img)


def numpy_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr)
