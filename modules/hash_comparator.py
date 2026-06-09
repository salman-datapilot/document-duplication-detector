"""
Hash Comparator
================
Perceptual hash similarity between two document images.
Uses pHash, dHash, and wHash (wavelet) averaged for robustness.
"""

from __future__ import annotations

import numpy as np
import imagehash

from modules.utils import cv2_to_pil


def compare_hashes(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """
    Compute perceptual hash similarity between two images.

    Averages pHash, dHash, and wHash (wavelet hash).
    wHash is more robust to minor perspective shifts than pHash/dHash alone.

    Returns
    -------
    float
        Similarity score in [0, 1]. 1.0 = identical hashes.
    """
    pil_a = cv2_to_pil(img_a)
    pil_b = cv2_to_pil(img_b)

    ph_sim = _hash_similarity(imagehash.phash(pil_a),  imagehash.phash(pil_b))
    dh_sim = _hash_similarity(imagehash.dhash(pil_a),  imagehash.dhash(pil_b))
    wh_sim = _hash_similarity(imagehash.whash(pil_a),  imagehash.whash(pil_b))

    return (ph_sim + dh_sim + wh_sim) / 3.0


def _hash_similarity(h1: imagehash.ImageHash, h2: imagehash.ImageHash) -> float:
    """Convert Hamming distance to a 0–1 similarity score."""
    max_bits = max(len(h1.hash.flatten()), 1)  # guard against zero-length hash
    distance = h1 - h2
    return float(np.clip(1.0 - distance / max_bits, 0.0, 1.0))
