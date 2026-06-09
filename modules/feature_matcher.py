"""
Feature Matcher
================
SIFT keypoint detection + BFMatcher (L2) + RANSAC homography verification.
SIFT is used over ORB for better scale/rotation invariance on real photos.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

import config


def match_features(
    img_a: np.ndarray,
    img_b: np.ndarray,
) -> Tuple[float, np.ndarray, Optional[np.ndarray]]:
    """
    Match SIFT features between two images and verify via homography.

    Returns
    -------
    score : float
        Match score in [0, 1].
    match_vis : np.ndarray
        BGR visualization of matched keypoints.
    homography : Optional[np.ndarray]
        3×3 homography matrix or None if insufficient matches.
    """
    gray_a = _to_gray(img_a)
    gray_b = _to_gray(img_b)

    sift = cv2.SIFT_create(nfeatures=config.SIFT_N_FEATURES)
    kp_a, des_a = sift.detectAndCompute(gray_a, None)
    kp_b, des_b = sift.detectAndCompute(gray_b, None)

    empty_vis = _make_side_by_side(img_a, img_b)

    if des_a is None or des_b is None or len(kp_a) < 4 or len(kp_b) < 4:
        return 0.0, empty_vis, None

    # L2 norm required for SIFT float descriptors
    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    raw_matches = matcher.knnMatch(des_a, des_b, k=2)

    good: list = []
    for m_pair in raw_matches:
        if len(m_pair) == 2:
            m, n = m_pair
            if m.distance < config.LOWE_RATIO * n.distance:
                good.append(m)

    if len(good) < config.MIN_MATCH_COUNT:
        # Too few matches for homography — give partial credit proportional to count
        score = min(len(good) / config.MIN_MATCH_COUNT, 1.0) * 0.4
        vis = _draw_matches(img_a, kp_a, img_b, kp_b, good)
        return score, vis, None

    src_pts = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, config.RANSAC_THRESHOLD)
    if H is None:
        # Matches exist but homography failed — half credit, no geometric verification
        score = min(len(good) / config.HOMOGRAPHY_MIN_INLIERS, 1.0) * 0.5
        vis = _draw_matches(img_a, kp_a, img_b, kp_b, good)
        return score, vis, None

    inliers = [good[i] for i in range(len(good)) if mask[i]]
    # quality × quantity: inlier ratio × capped inlier count
    inlier_ratio   = len(inliers) / max(len(good), 1)
    quantity_score = min(len(inliers) / config.HOMOGRAPHY_MIN_INLIERS, 1.0)
    score = inlier_ratio * quantity_score

    vis = _draw_matches(img_a, kp_a, img_b, kp_b, inliers)
    return float(np.clip(score, 0.0, 1.0)), vis, H


# ── Helpers ──────────────────────────────────────────────────────────


def _to_gray(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _draw_matches(img_a, kp_a, img_b, kp_b, matches: list) -> np.ndarray:
    capped = matches[: config.MATCH_MAX_LINES]
    flags = cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    return cv2.drawMatches(img_a, kp_a, img_b, kp_b, capped, None, flags=flags)


def _make_side_by_side(img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
    a = img_a if len(img_a.shape) == 3 else cv2.cvtColor(img_a, cv2.COLOR_GRAY2BGR)
    b = img_b if len(img_b.shape) == 3 else cv2.cvtColor(img_b, cv2.COLOR_GRAY2BGR)
    h = max(a.shape[0], b.shape[0])
    if a.shape[0] != h:
        a = cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h))
    if b.shape[0] != h:
        b = cv2.resize(b, (int(b.shape[1] * h / b.shape[0]), h))
    sep = np.full((h, 10, 3), 40, dtype=np.uint8)
    return np.hstack([a, sep, b])
