"""
Duplication Scorer
===================
Orchestrates all four signals and produces a final DuplicationResult.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

import config
from modules.document_detector import detect_document
from modules.feature_matcher import match_features
from modules.hash_comparator import compare_hashes
from modules.ocr_extractor import extract_text, text_similarity
from modules.preprocessing import preprocess_for_comparison


@dataclass
class DuplicationResult:
    verdict: str                    # DUPLICATE | LIKELY DUPLICATE | INCONCLUSIVE | NOT DUPLICATE | ANALYSIS FAILED
    confidence: float               # 0.0–1.0
    hash_score: float
    feature_score: float
    ssim_score: float
    ocr_score: float
    ocr_available: bool
    match_image: np.ndarray
    text_a: str
    text_b: str
    doc_detected_a: bool
    doc_detected_b: bool
    alignment_failed: bool = False  # True when homography alignment threw an error
    analysis_quality: str = "good"  # "good" | "degraded" | "failed"
    weights_used: Dict[str, float] = field(default_factory=dict)


def score_duplication(
    img_a: np.ndarray,
    img_b: np.ndarray,
    weights: Optional[Dict[str, float]] = None,
    use_ocr: bool = True,
) -> DuplicationResult:
    """
    Compare two document images and return a DuplicationResult.
    """
    w = dict(config.COMPARISON_WEIGHTS if weights is None else weights)

    # 1. Document detection + crop
    doc_a, detected_a = detect_document(img_a)
    doc_b, detected_b = detect_document(img_b)

    # 2. Preprocess (letterbox resize + brightness normalize)
    prep_a, prep_b = preprocess_for_comparison(doc_a, doc_b)

    # 3. Signal A — perceptual hash
    hash_score = _safe_signal(compare_hashes, prep_a, prep_b)

    # 4. Signal B — SIFT feature matching + homography
    try:
        feature_score, match_vis, homography = match_features(prep_a, prep_b)
        feature_score = _clamp(feature_score)
    except Exception:
        feature_score, match_vis, homography = 0.0, _empty_vis(prep_a, prep_b), None

    # 5. Signal C — SSIM (align via homography if available)
    ssim_score, alignment_failed = _compute_ssim(prep_a, prep_b, homography)

    # 6. Signal D — OCR text similarity
    text_a, text_b, ocr_score, ocr_available = "", "", 0.0, False
    if use_ocr:
        text_a = _safe_ocr(prep_a)
        text_b = _safe_ocr(prep_b)
        if text_a or text_b:
            ocr_score = _clamp(text_similarity(text_a, text_b))
            ocr_available = True

    # 7. Adjust weights: redistribute OCR weight if unavailable;
    #    redistribute SSIM weight if alignment failed
    active_w = _effective_weights(w, ocr_available, alignment_failed)

    # 8. Combined score with validated signals
    confidence = _clamp(
        active_w.get("feature", 0.0) * feature_score
        + active_w.get("ssim",    0.0) * ssim_score
        + active_w.get("hash",    0.0) * hash_score
        + active_w.get("ocr",     0.0) * ocr_score
    )

    # 9. Determine analysis quality
    all_signals = [hash_score, feature_score, ssim_score, ocr_score if ocr_available else None]
    active_signals = [s for s in all_signals if s is not None]
    quality = _analysis_quality(active_signals, detected_a, detected_b)

    # 10. Verdict — with conservative offset when full-image fallback was used
    doc_fallback = not detected_a or not detected_b
    verdict = _confidence_to_verdict(confidence, quality, doc_fallback)

    return DuplicationResult(
        verdict=verdict,
        confidence=confidence,
        hash_score=hash_score,
        feature_score=feature_score,
        ssim_score=ssim_score,
        ocr_score=ocr_score,
        ocr_available=ocr_available,
        match_image=match_vis,
        text_a=text_a,
        text_b=text_b,
        doc_detected_a=detected_a,
        doc_detected_b=detected_b,
        alignment_failed=alignment_failed,
        analysis_quality=quality,
        weights_used=active_w,
    )


# ── Helpers ──────────────────────────────────────────────────────────


def _safe_signal(fn, *args) -> float:
    """Call a signal function and return 0.0 on any exception."""
    try:
        return _clamp(fn(*args))
    except Exception:
        return 0.0


def _safe_ocr(img: np.ndarray) -> str:
    try:
        return extract_text(img)
    except Exception:
        return ""


def _clamp(v: float) -> float:
    """Clamp to [0, 1] and replace NaN/Inf with 0."""
    if math.isnan(v) or math.isinf(v):
        return 0.0
    return float(np.clip(v, 0.0, 1.0))


def _compute_ssim(
    img_a: np.ndarray,
    img_b: np.ndarray,
    homography: Optional[np.ndarray],
) -> tuple[float, bool]:
    """
    Compute SSIM, optionally aligning img_b to img_a via homography.
    Returns (ssim_score, alignment_failed).
    """
    gray_a = _to_gray(img_a)
    gray_b = _to_gray(img_b)
    alignment_failed = False

    if homography is not None:
        h, w = gray_a.shape[:2]
        try:
            gray_b = cv2.warpPerspective(gray_b, homography, (w, h))
        except Exception:
            alignment_failed = True  # log and continue with unaligned

    try:
        score, _ = ssim(gray_a, gray_b, full=True)
        return _clamp(score), alignment_failed
    except Exception:
        return 0.0, True


def _to_gray(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _empty_vis(img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
    a = img_a if len(img_a.shape) == 3 else cv2.cvtColor(img_a, cv2.COLOR_GRAY2BGR)
    b = img_b if len(img_b.shape) == 3 else cv2.cvtColor(img_b, cv2.COLOR_GRAY2BGR)
    sep = np.full((a.shape[0], 10, 3), 40, dtype=np.uint8)
    return np.hstack([a, sep, b])


def _effective_weights(
    w: Dict[str, float],
    ocr_available: bool,
    alignment_failed: bool,
) -> Dict[str, float]:
    """
    Redistribute OCR weight if OCR unavailable.
    Redistribute SSIM weight if alignment failed (SSIM on unaligned images is unreliable).
    """
    result = dict(w)

    if not ocr_available:
        result = _redistribute(result, "ocr")

    if alignment_failed:
        result = _redistribute(result, "ssim")

    return result


def _redistribute(w: Dict[str, float], remove_key: str) -> Dict[str, float]:
    """Remove *remove_key* from weights and redistribute its weight proportionally."""
    lost = w.get(remove_key, 0.0)
    if lost == 0.0:
        return w
    remaining = {k: v for k, v in w.items() if k != remove_key}
    total = sum(remaining.values())
    if total == 0:
        return remaining
    return {k: v + lost * (v / total) for k, v in remaining.items()}


def _analysis_quality(
    signals: list,
    detected_a: bool,
    detected_b: bool,
) -> str:
    """
    Classify the quality of the analysis run.
      failed   — all signals are 0 (comparison couldn't run at all)
      degraded — document detection failed on either image
      good     — normal run
    """
    if all(s == 0.0 for s in signals):
        return "failed"
    if not detected_a or not detected_b:
        return "degraded"
    return "good"


def _confidence_to_verdict(
    score: float, quality: str, doc_fallback: bool
) -> str:
    if quality == "failed":
        return "ANALYSIS FAILED"

    t = config.VERDICT_THRESHOLDS
    # Apply a +0.05 conservative offset on the duplicate threshold when the
    # comparison is running on full images (no document boundary found).
    offset = 0.05 if doc_fallback else 0.0

    if score >= t["duplicate"] + offset:
        return "DUPLICATE"
    if score >= t["likely_duplicate"] + offset:
        return "LIKELY DUPLICATE"
    if score >= t["inconclusive"]:
        return "INCONCLUSIVE"
    return "NOT DUPLICATE"
