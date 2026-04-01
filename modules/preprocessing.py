"""
Preprocessing Module
=====================
Normalise, denoise, and align image pairs before comparison.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
from skimage import exposure

import config
from modules.utils import resize_to_match


# ── Public API ───────────────────────────────────────────────────────

def preprocess_pipeline(
    img: np.ndarray,
    target_size: Tuple[int, int] = config.DEFAULT_IMAGE_SIZE,
    denoise: bool = True,
    equalize: bool = True,
) -> np.ndarray:
    """
    Full preprocessing pipeline for a single image.

    Steps executed in order:
        1. Convert to grayscale (if colour)
        2. Resize to target dimensions
        3. Denoise (optional)
        4. Histogram equalisation / CLAHE (optional)
    """
    img = _to_grayscale(img)
    img = resize_to_match(img, target_size)
    if denoise:
        img = _denoise(img)
    if equalize:
        img = _clahe(img)
    return img


def preprocess_pair(
    img_a: np.ndarray,
    img_b: np.ndarray,
    target_size: Tuple[int, int] = config.DEFAULT_IMAGE_SIZE,
    denoise: bool = True,
    equalize: bool = True,
    align: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Preprocess and optionally align two images.

    Returns the processed (img_a, img_b) tuple.
    """
    a = preprocess_pipeline(img_a, target_size, denoise, equalize)
    b = preprocess_pipeline(img_b, target_size, denoise, equalize)
    if align:
        a, b = _align_images(a, b)
    return a, b


# ── Internal helpers ─────────────────────────────────────────────────

def _to_grayscale(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _denoise(img: np.ndarray, h: int = 10) -> np.ndarray:
    """Non-local means denoising."""
    return cv2.fastNlMeansDenoising(img, None, h=h, templateWindowSize=7, searchWindowSize=21)


def _clahe(img: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """Contrast-Limited Adaptive Histogram Equalisation."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    return clahe.apply(img)


def _histogram_equalize(img: np.ndarray) -> np.ndarray:
    """Simple global histogram equalization."""
    return cv2.equalizeHist(img)


def _intensity_normalize(img: np.ndarray) -> np.ndarray:
    """Stretch intensity to full 0-255 range."""
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _align_images(
    ref: np.ndarray,
    moving: np.ndarray,
    max_features: int = 5000,
    good_match_pct: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Feature-based alignment using ORB + homography.
    *ref* stays fixed; *moving* is warped to match.
    Falls back to the original pair if alignment fails.
    """
    try:
        orb = cv2.ORB_create(max_features)
        kp1, des1 = orb.detectAndCompute(ref, None)
        kp2, des2 = orb.detectAndCompute(moving, None)

        if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
            return ref, moving

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches = matcher.knnMatch(des2, des1, k=2)

        # Lowe's ratio test
        good = []
        for m_n in matches:
            if len(m_n) == 2:
                m, n = m_n
                if m.distance < 0.75 * n.distance:
                    good.append(m)

        if len(good) < 4:
            return ref, moving

        src_pts = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if H is None:
            return ref, moving

        h, w = ref.shape[:2]
        aligned = cv2.warpPerspective(moving, H, (w, h))
        return ref, aligned
    except Exception:
        # If alignment fails for any reason, return originals
        return ref, moving
