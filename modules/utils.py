"""
General-purpose helpers used across the project.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

import config


def load_image_from_bytes(buf: bytes, grayscale: bool = True) -> np.ndarray:
    """Decode raw bytes into an OpenCV image array."""
    arr = np.frombuffer(buf, dtype=np.uint8)
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imdecode(arr, flag)
    if img is None:
        raise ValueError("Could not decode image from the provided bytes.")
    return img


def load_image_from_path(path: str | Path, grayscale: bool = True) -> np.ndarray:
    """Read an image file from disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imread(str(path), flag)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    return img


def pil_to_cv2(pil_img: Image.Image, grayscale: bool = True) -> np.ndarray:
    """Convert a PIL Image to an OpenCV array."""
    if grayscale:
        pil_img = pil_img.convert("L")
        return np.array(pil_img)
    pil_img = pil_img.convert("RGB")
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def cv2_to_pil(img: np.ndarray) -> Image.Image:
    """Convert an OpenCV array to a PIL Image."""
    if len(img.shape) == 2:
        return Image.fromarray(img, mode="L")
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def validate_image_format(filename: str) -> bool:
    """Check if file extension is in the supported set."""
    return Path(filename).suffix.lower() in config.SUPPORTED_FORMATS


def resize_to_match(
    img: np.ndarray,
    target_size: Tuple[int, int] = config.DEFAULT_IMAGE_SIZE,
) -> np.ndarray:
    """Resize an image to target (width, height)."""
    return cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)


def ensure_same_shape(
    img_a: np.ndarray, img_b: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize both images to the same dimensions (uses config default)."""
    target = config.DEFAULT_IMAGE_SIZE
    return resize_to_match(img_a, target), resize_to_match(img_b, target)


def numpy_to_bytes(img: np.ndarray, fmt: str = ".png") -> bytes:
    """Encode an OpenCV image to bytes (PNG by default)."""
    success, encoded = cv2.imencode(fmt, img)
    if not success:
        raise RuntimeError("Failed to encode image.")
    return encoded.tobytes()


def overlay_colormap(gray: np.ndarray, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """Apply a colormap to a single-channel image and return BGR result."""
    return cv2.applyColorMap(gray, colormap)
