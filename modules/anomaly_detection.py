"""
Anomaly Detection Module
=========================
Extract anomaly regions, bounding boxes, and severity scores from
comparison results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config
from modules.comparison import ComparisonResult


@dataclass
class AnomalyRegion:
    """Describes a single detected anomaly region."""
    bbox: Tuple[int, int, int, int]   # (x, y, w, h)
    area: int
    centroid: Tuple[int, int]
    mean_intensity: float             # average diff intensity in the region
    contour: np.ndarray               # raw contour points
    confidence: float = 0.0           # 0-1 score
    severity: str = "low"             # low / medium / high


@dataclass
class AnomalyReport:
    """Aggregated detection output."""
    regions: List[AnomalyRegion] = field(default_factory=list)
    total_anomaly_area: int = 0
    anomaly_score: float = 0.0        # overall 0-1 score
    severity: str = "low"
    summary: str = ""


def detect_anomalies(
    comparison: ComparisonResult,
    diff_map: Optional[np.ndarray] = None,
    min_area: int = config.DEFAULT_MIN_ANOMALY_AREA,
    image_for_intensity: Optional[np.ndarray] = None,
) -> AnomalyReport:
    """
    Run contour-based anomaly detection on a thresholded comparison mask.

    Parameters
    ----------
    comparison : ComparisonResult
    diff_map : np.ndarray, optional
        Raw diff map for intensity measurements. Defaults to comparison.diff_map.
    min_area : int
        Ignore contours smaller than this pixel area.
    image_for_intensity : np.ndarray, optional
        Image used to compute mean intensity of each anomaly region.

    Returns
    -------
    AnomalyReport
    """
    mask = comparison.thresholded
    if mask is None:
        return AnomalyReport(summary="No thresholded mask available.")

    if diff_map is None:
        diff_map = comparison.diff_map

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    regions: List[AnomalyRegion] = []
    total_area = 0

    for cnt in contours:
        area = int(cv2.contourArea(cnt))
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        M = cv2.moments(cnt)
        cx = int(M["m10"] / (M["m00"] + 1e-6))
        cy = int(M["m01"] / (M["m00"] + 1e-6))

        # Mean intensity of the raw diff inside the contour
        roi_mask = np.zeros(diff_map.shape[:2], dtype=np.uint8)
        cv2.drawContours(roi_mask, [cnt], -1, 255, -1)
        mean_val = float(cv2.mean(diff_map, mask=roi_mask)[0])

        # Confidence: normalised mean intensity (higher = more anomalous)
        confidence = min(mean_val / 255.0, 1.0)
        severity = _score_to_severity(confidence)

        regions.append(
            AnomalyRegion(
                bbox=(x, y, w, h),
                area=area,
                centroid=(cx, cy),
                mean_intensity=round(mean_val, 2),
                contour=cnt,
                confidence=round(confidence, 3),
                severity=severity,
            )
        )
        total_area += area

    # Sort by confidence descending
    regions.sort(key=lambda r: r.confidence, reverse=True)

    # Overall score: combine area fraction + mean confidence
    img_area = mask.shape[0] * mask.shape[1]
    area_fraction = total_area / img_area if img_area > 0 else 0
    avg_conf = (
        sum(r.confidence for r in regions) / len(regions)
        if regions
        else 0.0
    )
    overall_score = min(0.4 * area_fraction * 10 + 0.6 * avg_conf, 1.0)
    overall_severity = _score_to_severity(overall_score)

    summary = _build_summary(regions, overall_score, overall_severity, comparison)

    return AnomalyReport(
        regions=regions,
        total_anomaly_area=total_area,
        anomaly_score=round(overall_score, 3),
        severity=overall_severity,
        summary=summary,
    )


# ── Helpers ──────────────────────────────────────────────────────────

def _score_to_severity(score: float) -> str:
    for label, (lo, hi) in config.SEVERITY_BANDS.items():
        if lo <= score < hi:
            return label
    return "high"


def _build_summary(
    regions: List[AnomalyRegion],
    score: float,
    severity: str,
    comparison: ComparisonResult,
) -> str:
    n = len(regions)
    if n == 0:
        return "✅ No significant anomalies detected between the two scans."

    lines = [
        f"⚠️ Detected **{n}** anomaly region{'s' if n > 1 else ''}.",
        f"Overall anomaly score: **{score:.2f}** — Severity: **{severity.upper()}**.",
    ]

    if comparison.ssim_score is not None:
        lines.append(
            f"Structural Similarity (SSIM): **{comparison.ssim_score:.4f}** "
            f"(1.0 = identical)."
        )

    # Top-3 regions
    for i, r in enumerate(regions[:3], 1):
        lines.append(
            f"  • Region {i}: area={r.area}px, confidence={r.confidence:.2f}, "
            f"severity={r.severity}, location=({r.centroid[0]}, {r.centroid[1]})"
        )

    if severity == "high":
        lines.append("\n🔴 **High severity** — manual inspection recommended.")
    elif severity == "medium":
        lines.append("\n🟡 **Medium severity** — further review advised.")
    else:
        lines.append("\n🟢 **Low severity** — minor differences detected.")

    return "\n".join(lines)
