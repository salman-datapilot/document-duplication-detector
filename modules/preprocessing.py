"""
Preprocessing Module
=====================
Normalize and prepare document image pairs for comparison.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

import config

_PAD_COLOR = (128, 128, 128)  # neutral gray padding for letterbox


def preprocess_for_comparison(
    img_a: np.ndarray,
    img_b: np.ndarray,
    target_size: Tuple[int, int] = config.DEFAULT_IMAGE_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Letterbox-resize and brightness-normalize a document image pair.
    Color is preserved — document colors (logos, photos) are meaningful.
    """
    a = _normalize_single(img_a, target_size)
    b = _normalize_single(img_b, target_size)
    return a, b


def normalize_brightness(img: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE on the L-channel of LAB color space to normalize brightness
    while preserving hue and saturation.
    """
    if len(img.shape) == 2:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


# ── Internal helpers ─────────────────────────────────────────────────


def _normalize_single(img: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    img = _ensure_bgr(img)
    img = _letterbox(img, target_size)
    img = normalize_brightness(img)
    return img


def _letterbox(img: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    Resize to fit within target_size while preserving aspect ratio.
    Pad remaining area with neutral gray.
    """
    tw, th = target_size
    ih, iw = img.shape[:2]
    scale = min(tw / iw, th / ih)
    new_w, new_h = int(iw * scale), int(ih * scale)

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.full((th, tw, 3), _PAD_COLOR, dtype=np.uint8)
    x_off = (tw - new_w) // 2
    y_off = (th - new_h) // 2
    canvas[y_off: y_off + new_h, x_off: x_off + new_w] = resized
    return canvas


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img
