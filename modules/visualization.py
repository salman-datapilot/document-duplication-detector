"""
Visualization Module
=====================
Render heatmaps, overlays, bounding boxes, and side-by-side composites.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

import config
from modules.anomaly_detection import AnomalyRegion, AnomalyReport
from modules.comparison import ComparisonResult
from modules.utils import overlay_colormap


def draw_anomaly_overlay(
    base_image: np.ndarray,
    report: AnomalyReport,
    box_color: Tuple[int, int, int] = config.BOUNDING_BOX_COLOR,
    thickness: int = config.BOUNDING_BOX_THICKNESS,
    show_labels: bool = True,
) -> np.ndarray:
    """
    Draw bounding boxes and labels on top of the base image.

    Returns a BGR colour image.
    """
    if len(base_image.shape) == 2:
        canvas = cv2.cvtColor(base_image, cv2.COLOR_GRAY2BGR)
    else:
        canvas = base_image.copy()

    for i, region in enumerate(report.regions, 1):
        x, y, w, h = region.bbox
        # Colour-code by severity
        colour = _severity_colour(region.severity)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), colour, thickness)

        if show_labels:
            label = f"#{i} {region.severity.upper()} ({region.confidence:.0%})"
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.45
            t_thick = 1
            (tw, th), _ = cv2.getTextSize(label, font, scale, t_thick)
            # Background for text
            cv2.rectangle(canvas, (x, y - th - 6), (x + tw + 4, y), colour, -1)
            cv2.putText(canvas, label, (x + 2, y - 4), font, scale, (0, 0, 0), t_thick)

    return canvas


def create_heatmap(diff_map: np.ndarray) -> np.ndarray:
    """Apply JET colourmap to a greyscale diff map. Returns BGR."""
    return overlay_colormap(diff_map, cv2.COLORMAP_JET)


def create_diff_overlay(
    base_image: np.ndarray,
    diff_map: np.ndarray,
    alpha: float = config.OVERLAY_ALPHA,
) -> np.ndarray:
    """
    Blend a coloured heatmap of *diff_map* on top of *base_image*.
    """
    if len(base_image.shape) == 2:
        base_bgr = cv2.cvtColor(base_image, cv2.COLOR_GRAY2BGR)
    else:
        base_bgr = base_image.copy()

    heatmap = create_heatmap(diff_map)
    blended = cv2.addWeighted(heatmap, alpha, base_bgr, 1 - alpha, 0)
    return blended


def side_by_side(
    img_a: np.ndarray,
    img_b: np.ndarray,
    labels: Tuple[str, str] = ("Previous Scan", "Current Scan"),
    gap: int = 10,
) -> np.ndarray:
    """
    Create a horizontal side-by-side composite of two images.
    """
    # Ensure same height
    ha, wa = img_a.shape[:2]
    hb, wb = img_b.shape[:2]
    target_h = max(ha, hb)
    if ha != target_h:
        img_a = cv2.resize(img_a, (int(wa * target_h / ha), target_h))
    if hb != target_h:
        img_b = cv2.resize(img_b, (int(wb * target_h / hb), target_h))

    # Convert to BGR if needed
    if len(img_a.shape) == 2:
        img_a = cv2.cvtColor(img_a, cv2.COLOR_GRAY2BGR)
    if len(img_b.shape) == 2:
        img_b = cv2.cvtColor(img_b, cv2.COLOR_GRAY2BGR)

    separator = np.ones((target_h, gap, 3), dtype=np.uint8) * 40
    composite = np.hstack([img_a, separator, img_b])

    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(composite, labels[0], (10, 30), font, 0.7, (0, 255, 200), 2)
    cv2.putText(composite, labels[1], (img_a.shape[1] + gap + 10, 30), font, 0.7, (0, 255, 200), 2)

    return composite


def create_matplotlib_figure(
    prev_img: np.ndarray,
    curr_img: np.ndarray,
    diff_map: np.ndarray,
    overlay_img: np.ndarray,
    report: AnomalyReport,
) -> Figure:
    """
    Generate a polished multi-panel matplotlib figure for export.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("ZATCA X-Ray Anomaly Comparison Report", fontsize=14, fontweight="bold")

    axes[0, 0].imshow(prev_img, cmap="gray")
    axes[0, 0].set_title("Previous Scan")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(curr_img, cmap="gray")
    axes[0, 1].set_title("Current Scan")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(diff_map, cmap="hot")
    axes[1, 0].set_title("Difference Heatmap")
    axes[1, 0].axis("off")

    if len(overlay_img.shape) == 3:
        axes[1, 1].imshow(cv2.cvtColor(overlay_img, cv2.COLOR_BGR2RGB))
    else:
        axes[1, 1].imshow(overlay_img, cmap="gray")
    axes[1, 1].set_title(f"Anomaly Overlay — Score: {report.anomaly_score:.2f}")
    axes[1, 1].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


# ── Internal helpers ─────────────────────────────────────────────────

def _severity_colour(severity: str) -> Tuple[int, int, int]:
    """Return BGR colour for severity level."""
    return {
        "low":    (0, 200, 0),      # green
        "medium": (0, 180, 255),    # orange
        "high":   (0, 0, 255),      # red
    }.get(severity, (255, 255, 255))
