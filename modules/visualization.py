"""
Visualization Module
=====================
Side-by-side comparisons, feature match lines, and score breakdown charts.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

import config


def side_by_side(
    img_a: np.ndarray,
    img_b: np.ndarray,
    labels: Tuple[str, str] = ("Document A", "Document B"),
    gap: int = 10,
) -> np.ndarray:
    """Create a horizontal composite of two BGR images with labels."""
    a = _ensure_bgr(img_a)
    b = _ensure_bgr(img_b)

    ha, wa = a.shape[:2]
    hb, wb = b.shape[:2]
    target_h = max(ha, hb)
    if ha != target_h:
        a = cv2.resize(a, (int(wa * target_h / ha), target_h))
    if hb != target_h:
        b = cv2.resize(b, (int(wb * target_h / hb), target_h))

    separator = np.full((target_h, gap, 3), 40, dtype=np.uint8)
    composite = np.hstack([a, separator, b])

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(composite, labels[0], (10, 28), font, 0.7, (0, 230, 200), 2)
    cv2.putText(composite, labels[1], (a.shape[1] + gap + 10, 28), font, 0.7, (0, 230, 200), 2)

    return composite


def score_breakdown_chart(
    hash_score: float,
    feature_score: float,
    ssim_score: float,
    ocr_score: float,
    ocr_available: bool,
    confidence: float,
    verdict: str,
) -> Figure:
    """
    Horizontal bar chart showing individual signal scores and the combined verdict.
    """
    labels = ["Perceptual Hash", "Feature Match", "SSIM", "OCR Text"]
    values = [hash_score, feature_score, ssim_score, ocr_score]
    colors = [_score_color(v) for v in values]

    if not ocr_available:
        labels[-1] = "OCR Text (N/A)"
        colors[-1] = "#888888"

    verdict_color = {
        "DUPLICATE": "#e74c3c",
        "LIKELY DUPLICATE": "#e67e22",
        "INCONCLUSIVE": "#f1c40f",
        "NOT DUPLICATE": "#2ecc71",
    }.get(verdict, "#95a5a6")

    fig, (ax_bars, ax_verdict) = plt.subplots(
        1, 2, figsize=(10, 3.5),
        gridspec_kw={"width_ratios": [3, 1]},
    )
    fig.patch.set_facecolor("#1a1a2e")
    for ax in (ax_bars, ax_verdict):
        ax.set_facecolor("#16213e")

    bars = ax_bars.barh(labels, values, color=colors, height=0.5, edgecolor="#333")
    ax_bars.set_xlim(0, 1)
    ax_bars.set_xlabel("Score", color="white")
    ax_bars.set_title("Signal Breakdown", color="white", fontsize=11)
    ax_bars.tick_params(colors="white")
    for spine in ax_bars.spines.values():
        spine.set_edgecolor("#444")

    for bar, val in zip(bars, values):
        ax_bars.text(
            min(val + 0.02, 0.95), bar.get_y() + bar.get_height() / 2,
            f"{val:.0%}", va="center", color="white", fontsize=9,
        )

    ax_verdict.set_xlim(0, 1)
    ax_verdict.set_ylim(0, 1)
    ax_verdict.axis("off")
    ax_verdict.add_patch(
        plt.Rectangle((0.05, 0.35), 0.9, 0.3, color=verdict_color, zorder=1)
    )
    ax_verdict.text(
        0.5, 0.50, verdict, ha="center", va="center",
        color="white", fontsize=9, fontweight="bold", zorder=2,
    )
    ax_verdict.text(
        0.5, 0.25, f"{confidence:.0%} confidence",
        ha="center", va="center", color="#cccccc", fontsize=9,
    )
    ax_verdict.set_title("Verdict", color="white", fontsize=11)

    plt.tight_layout(pad=1.2)
    return fig


# ── Helpers ──────────────────────────────────────────────────────────


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def _score_color(score: float) -> str:
    if score >= 0.75:
        return "#e74c3c"   # red → high similarity
    if score >= 0.50:
        return "#e67e22"   # orange
    if score >= 0.30:
        return "#f1c40f"   # yellow
    return "#2ecc71"       # green → low similarity / not duplicate
