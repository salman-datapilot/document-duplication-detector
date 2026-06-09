"""
Ingestion Module
=================
Load document images from Streamlit uploads or filesystem paths.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import config
from modules.utils import (
    load_image_from_bytes,
    load_image_from_path,
    validate_image_format,
)


def ingest_uploaded_file(uploaded_file) -> np.ndarray:
    """
    Read a Streamlit UploadedFile object into a BGR OpenCV array.

    Raises ValueError for unsupported formats.
    """
    if not validate_image_format(uploaded_file.name):
        raise ValueError(
            f"Unsupported format: {uploaded_file.name}. "
            f"Accepted: {', '.join(sorted(config.SUPPORTED_FORMATS))}"
        )
    raw = uploaded_file.read()
    return load_image_from_bytes(raw, grayscale=False)


def ingest_from_path(path: str | Path) -> np.ndarray:
    """Load a document image from a filesystem path (BGR)."""
    return load_image_from_path(path, grayscale=False)
