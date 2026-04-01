"""
Comparison Module
==================
Compute difference maps and structural similarity between two
preprocessed images.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

import config


@dataclass
class ComparisonResult:
    """Container for the outputs of a comparison run."""
    diff_map: np.ndarray                  # absolute difference (grayscale 0-255)
    ssim_score: Optional[float] = None    # overall SSIM score (0-1)
    ssim_diff: Optional[np.ndarray] = None  # per-pixel SSIM diff map
    thresholded: Optional[np.ndarray] = None  # binary mask after thresholding
    method: str = ""


def compare_absolute(
    img_a: np.ndarray,
    img_b: np.ndarray,
    threshold: int = config.DEFAULT_SENSITIVITY_THRESHOLD,
) -> ComparisonResult:
    """
    Pixel-wise absolute difference with thresholding.
    """
    diff = cv2.absdiff(img_a, img_b)
    _, thresh = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
    # Morphological close to clean small holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    return ComparisonResult(
        diff_map=diff,
        thresholded=thresh,
        method="Absolute Difference",
    )


def compare_ssim(
    img_a: np.ndarray,
    img_b: np.ndarray,
    threshold: int = config.DEFAULT_SENSITIVITY_THRESHOLD,
) -> ComparisonResult:
    """
    Structural Similarity Index comparison.

    Returns the overall score and a per-pixel difference map.
    """
    score, ssim_full = ssim(img_a, img_b, full=True)
    # ssim_full is float64 in [0, 1]. Invert and scale to 0-255.
    ssim_diff = (1.0 - ssim_full) * 255
    ssim_diff = ssim_diff.astype(np.uint8)

    _, thresh = cv2.threshold(ssim_diff, threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    return ComparisonResult(
        diff_map=ssim_diff,
        ssim_score=round(float(score), 4),
        ssim_diff=ssim_diff,
        thresholded=thresh,
        method="SSIM",
    )


def compare_combined(
    img_a: np.ndarray,
    img_b: np.ndarray,
    threshold: int = config.DEFAULT_SENSITIVITY_THRESHOLD,
    abs_weight: float = 0.5,
    ssim_weight: float = 0.5,
) -> ComparisonResult:
    """
    Weighted combination of absolute difference and SSIM diff maps.
    """
    abs_res = compare_absolute(img_a, img_b, threshold)
    ssim_res = compare_ssim(img_a, img_b, threshold)

    # Blend the two difference maps
    blended = cv2.addWeighted(
        abs_res.diff_map, abs_weight,
        ssim_res.diff_map, ssim_weight,
        0,
    ).astype(np.uint8)

    _, thresh = cv2.threshold(blended, threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    return ComparisonResult(
        diff_map=blended,
        ssim_score=ssim_res.ssim_score,
        ssim_diff=ssim_res.ssim_diff,
        thresholded=thresh,
        method="Combined (Diff + SSIM)",
    )


def run_comparison(
    img_a: np.ndarray,
    img_b: np.ndarray,
    method: str = config.DEFAULT_COMPARISON_METHOD,
    threshold: int = config.DEFAULT_SENSITIVITY_THRESHOLD,
) -> ComparisonResult:
    """
    Dispatch to the selected comparison method.
    """
    if method == "Absolute Difference":
        return compare_absolute(img_a, img_b, threshold)
    elif method == "SSIM (Structural Similarity)":
        return compare_ssim(img_a, img_b, threshold)
    elif method == "Combined (Diff + SSIM)":
        return compare_combined(img_a, img_b, threshold)
    else:
        raise ValueError(f"Unknown comparison method: {method}")
