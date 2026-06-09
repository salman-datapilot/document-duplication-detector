"""
OCR Extractor
==============
Extract text from document images using EasyOCR and compute text similarity.
"""

from __future__ import annotations

import difflib
import re
import string
from functools import lru_cache
from typing import List

import numpy as np

import config


@lru_cache(maxsize=1)
def _get_reader():
    """Lazy-load EasyOCR reader (downloads models on first use)."""
    import easyocr
    return easyocr.Reader(config.OCR_LANGUAGES, gpu=False, verbose=False)


def extract_text(img: np.ndarray) -> str:
    """
    Run EasyOCR on *img* and return all detected text joined into a single string.

    Returns an empty string if OCR fails or finds nothing.
    """
    try:
        reader = _get_reader()
        results = reader.readtext(img, detail=0, paragraph=False)
        return " ".join(str(r) for r in results)
    except Exception:
        return ""


def text_similarity(text_a: str, text_b: str) -> float:
    """
    Compute normalised similarity between two text strings.

    Uses token-level SequenceMatcher on normalised text.
    Returns 0.0 if either string is empty (signal excluded upstream).
    """
    norm_a = _normalize(text_a)
    norm_b = _normalize(text_b)

    if not norm_a or not norm_b:
        return 0.0

    return difflib.SequenceMatcher(None, norm_a, norm_b).ratio()


def _normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text
