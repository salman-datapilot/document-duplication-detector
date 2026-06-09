"""
Document Detector
==================
Detect and perspective-correct a document from a camera-captured photo.
Falls back to the full image if no clear document boundary is found.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

import config

_MIN_POINT_DISTANCE = 20      # pixels — reject degenerate quads
_VALID_ASPECT_RANGE = (0.3, 4.0)  # width/height — valid document shapes


def detect_document(img: np.ndarray) -> Tuple[np.ndarray, bool]:
    """
    Locate the document in *img*, crop it, and return a flat top-down view.

    Returns
    -------
    (cropped_doc, was_detected) : Tuple[np.ndarray, bool]
        *cropped_doc* is BGR. *was_detected* is True when a clear boundary
        was found and the perspective transform succeeded.
    """
    if len(img.shape) == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        bgr = img.copy()

    quad = _find_document_quad(bgr)
    if quad is None:
        return bgr, False

    result = _four_point_transform(bgr, quad)
    if result is None:
        return bgr, False

    return result, True


# ── Internal helpers ─────────────────────────────────────────────────


def _find_document_quad(bgr: np.ndarray) -> np.ndarray | None:
    """
    Return the four corner points of the largest valid document quadrilateral,
    or None if none found.
    """
    h, w = bgr.shape[:2]
    min_area = h * w * config.DOC_DETECTION_MIN_AREA_RATIO

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive Canny: thresholds derived from image median intensity
    median = float(np.median(blurred))
    low  = max(0.0,   0.66 * median)
    high = min(255.0, 1.33 * median)
    edges = cv2.Canny(blurred, low, high)

    # Dilate to close small edge gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for cnt in contours[:15]:
        area = cv2.contourArea(cnt)
        if area < min_area:
            break

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        if len(approx) != 4:
            continue

        pts = approx.reshape(4, 2).astype(np.float32)
        if not _is_valid_quad(pts):
            continue

        return pts

    return None


def _is_valid_quad(pts: np.ndarray) -> bool:
    """Return True if the quadrilateral has a plausible document aspect ratio
    and no degenerate (near-duplicate) corner points."""
    # Check for degenerate points (any two corners too close together)
    for i in range(4):
        for j in range(i + 1, 4):
            if np.linalg.norm(pts[i] - pts[j]) < _MIN_POINT_DISTANCE:
                return False

    # Check aspect ratio of bounding box
    x, y, bw, bh = cv2.boundingRect(pts.astype(np.int32))
    if bh == 0:
        return False
    ratio = bw / bh
    lo, hi = _VALID_ASPECT_RANGE
    return lo <= ratio <= hi


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Order four points as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _four_point_transform(img: np.ndarray, pts: np.ndarray) -> np.ndarray | None:
    """Apply perspective transform. Returns None on any failure."""
    try:
        rect = _order_points(pts)
        tl, tr, br, bl = rect

        width_a = np.linalg.norm(br - bl)
        width_b = np.linalg.norm(tr - tl)
        max_w = max(int(width_a), int(width_b))

        height_a = np.linalg.norm(tr - br)
        height_b = np.linalg.norm(tl - bl)
        max_h = max(int(height_a), int(height_b))

        if max_w <= 0 or max_h <= 0:
            return None

        dst = np.array(
            [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
            dtype=np.float32,
        )
        M = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(img, M, (max_w, max_h))
    except Exception:
        return None
